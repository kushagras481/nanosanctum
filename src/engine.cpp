#include "engine.h"

#include "budget.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace ns {

namespace {

llama_context_ptr fit_ctx(llama_model *model, const engine_cfg &cfg) {
   const auto mem = read_mem();
   if (!mem) {
      throw std::runtime_error("system memory use is unavailable");
   }
   const uint32_t n = fit_cells(cfg.mem_limit, mem->used() + cfg.mem_reserve, cell_bytes(model),
                                cfg.n_ctx);
   return open_largest(n, [&](uint32_t n_ctx) -> llama_context_ptr {
      auto ctx = make_ctx(model, n_ctx, cfg.n_batch, cfg.n_slots);
      const auto now = read_mem();
      return ctx && now && now->used() <= cfg.mem_limit ? std::move(ctx) : nullptr;
   });
}

llama_context_ptr open_ctx(llama_model *model, const engine_cfg &cfg) {
   if (static_cast<size_t>(cfg.n_slots) + cfg.n_hold > llama_max_parallel_sequences()) {
      throw std::invalid_argument("too many slots and cached segments");
   }
   auto ctx = cfg.mem_limit > 0 ? fit_ctx(model, cfg)
                                : make_ctx(model, cfg.n_ctx, cfg.n_batch, cfg.n_slots);
   if (!ctx) {
      throw std::runtime_error("failed to create context");
   }
   return ctx;
}

llama_sampler_ptr make_no_eog(const llama_vocab *vocab) {
   const token n_vocab = llama_vocab_n_tokens(vocab);
   std::vector<llama_logit_bias> bias;
   for (token t = 0; t < n_vocab; t++) {
      if (llama_vocab_is_eog(vocab, t)) {
         bias.push_back({t, -INFINITY});
      }
   }
   llama_sampler_ptr chain{llama_sampler_chain_init(llama_sampler_chain_default_params())};
   if (!chain) {
      return nullptr;
   }
   auto *block = llama_sampler_init_logit_bias(n_vocab, static_cast<int32_t>(bias.size()),
                                               bias.data());
   llama_sampler_chain_add(chain.get(), block);
   llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
   return chain;
}

}

void llama_mem::copy(seq_id src, seq_id dst, uint32_t p0, uint32_t p1) {
   llama_memory_seq_cp(mem_, src, dst, static_cast<llama_pos>(p0), static_cast<llama_pos>(p1));
}

void llama_mem::remove(seq_id seq, uint32_t p0, uint32_t p1) {
   if (!llama_memory_seq_rm(mem_, seq, static_cast<llama_pos>(p0), static_cast<llama_pos>(p1))) {
      throw std::runtime_error("failed to remove cached cells");
   }
}

void llama_mem::clear(seq_id seq) {
   if (!llama_memory_seq_rm(mem_, seq, -1, -1)) {
      throw std::runtime_error("failed to clear a sequence");
   }
}

engine::engine(llama_model *model, const engine_cfg &cfg)
    : vocab_{llama_model_get_vocab(model)}, ctx_{open_ctx(model, cfg)}, mem_{ctx_.get()},
      batch_{llama_batch_ext_init(ctx_.get())}, smpl_{llama_sampler_init_greedy()},
      no_eog_smpl_{make_no_eog(vocab_)},
      sched_{{llama_n_ctx(ctx_.get()), cfg.n_slots, llama_n_batch(ctx_.get()), cfg.n_prefill,
              cfg.n_hold, cfg.join},
             mem_} {
   if (!batch_ || !smpl_ || !no_eog_smpl_) {
      throw std::runtime_error("failed to create batch or sampler");
   }
}

std::optional<req_id> engine::submit(std::vector<token> toks, uint32_t n_gen,
                                     bool ignore_eog) {
   const token n_vocab = llama_vocab_n_tokens(vocab_);
   if (std::ranges::any_of(toks, [&](token t) { return t < 0 || t >= n_vocab; })) {
      return std::nullopt;
   }
   const auto req = sched_.submit(std::move(toks), n_gen);
   if (req && ignore_eog) {
      no_eog_.insert(*req);
   }
   return req;
}

bool engine::cancel(req_id req) {
   no_eog_.erase(req);
   return sched_.cancel(req);
}

gen_stats engine::stats() const {
   const auto &kv = sched_.ledger();
   const auto &pc = sched_.cache();
   return {kv.cap(),          kv.used(),           kv.committed(), pc.n_idle(), kv.shared(),
           sched_.n_active(), sched_.n_waiting(), pc.n_nodes(),   pc.stats()};
}

std::vector<event> engine::step() {
   const auto items = sched_.plan();
   if (items.empty()) {
      return {};
   }

   llama_batch_ext_clear(batch_.get());
   for (const auto &it : items) {
      if (!push(batch_.get(), it.seq, it.tok, it.pos, it.out)) {
         throw std::runtime_error("batch rejected a planned token");
      }
   }
   const int rc = llama_process(ctx_.get(), LLAMA_PROCESS_TYPE_DECODE, batch_.get());
   if (rc != 0) {
      const auto &kv = sched_.ledger();
      throw std::runtime_error("decode failed: rc=" + std::to_string(rc) +
                               " batch=" + std::to_string(items.size()) +
                               " used=" + std::to_string(kv.used()) +
                               " cap=" + std::to_string(kv.cap()));
   }
   sched_.commit(items);

   std::vector<event> evs;
   for (size_t i = 0; i < items.size(); i++) {
      if (!items[i].out) {
         continue;
      }
      const seq_id seq = items[i].seq;
      const req_id req = sched_.req_at(seq);
      const size_t n_cached = sched_.cached_at(seq);
      auto *smpl = no_eog_.contains(req) ? no_eog_smpl_.get() : smpl_.get();
      const token tok = llama_sampler_sample(smpl, ctx_.get(), static_cast<int32_t>(i));
      const bool eog = llama_vocab_is_eog(vocab_, tok);
      const bool done = sched_.accept(seq, tok, eog);
      if (done) {
         no_eog_.erase(req);
      }
      evs.push_back({req, tok, n_cached, eog, done});
   }
   return evs;
}

}
