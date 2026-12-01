#include "scheduler.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ns {

scheduler::scheduler(const sched_cfg &cfg, kv_mem &mem)
    : cfg_{cfg}, mem_{mem}, kv_{cfg.n_cells},
      cache_{kv_, mem_, static_cast<seq_id>(cfg.n_slots), cfg.n_hold}, slots_(cfg.n_slots) {
   if (cfg.n_cells == 0 || cfg.n_slots == 0 || cfg.n_prefill == 0 || cfg.n_batch < cfg.n_slots) {
      throw std::invalid_argument("invalid scheduler config");
   }
}

const scheduler::slot &scheduler::slot_at(seq_id seq) const {
   if (seq < 0 || static_cast<size_t>(seq) >= slots_.size() || !slots_[seq]) {
      throw std::logic_error("inactive slot");
   }
   return *slots_[seq];
}

scheduler::slot &scheduler::slot_at(seq_id seq) {
   return const_cast<slot &>(std::as_const(*this).slot_at(seq));
}

req_id scheduler::req_at(seq_id seq) const { return slot_at(seq).req; }

size_t scheduler::n_active() const {
   return std::ranges::count_if(slots_, [](const auto &s) { return s.has_value(); });
}

std::optional<req_id> scheduler::submit(std::vector<token> toks, uint32_t n_gen) {
   if (toks.empty() || n_gen == 0) {
      return std::nullopt;
   }
   const uint64_t n_rsv = static_cast<uint64_t>(toks.size()) + n_gen - 1;
   if (n_rsv > kv_.cap()) {
      return std::nullopt;
   }
   const req_id id = next_++;
   wait_.push_back({id, std::move(toks), n_gen, static_cast<uint32_t>(n_rsv)});
   return id;
}

void scheduler::join() {
   for (size_t i = 0; i < slots_.size(); i++) {
      auto &s = slots_[i];
      if (s && s->n_past < s->n_prompt) {
         const size_t len = cache_.join(static_cast<seq_id>(i), s->first(s->n_prompt - 1));
         if (len > s->n_past) {
            s->n_cached += len - s->n_past;
            s->n_past = len;
         }
      }
   }
}

void scheduler::admit() {
   while (!wait_.empty()) {
      const auto it = std::ranges::find_if(slots_, [](const auto &s) { return !s.has_value(); });
      if (it == slots_.end()) {
         return;
      }
      auto &r = wait_.front();
      const size_t n_prompt = r.toks.size();
      const auto n_past = cache_.admit(static_cast<seq_id>(it - slots_.begin()),
                                       std::span{r.toks}.first(n_prompt - 1), r.n_rsv);
      if (!n_past) {
         return;
      }
      it->emplace(slot{r.id, std::move(r.toks), n_prompt, *n_past, *n_past, r.n_gen});
      wait_.pop_front();
   }
}

item scheduler::item_at(seq_id seq, size_t pos) const {
   const auto &toks = slots_[seq]->toks;
   return {seq, toks[pos], static_cast<int32_t>(pos), pos + 1 == toks.size()};
}

std::vector<item> scheduler::plan() {
   if (cfg_.join) {
      join();
   }
   admit();

   std::vector<item> items;
   std::vector<seq_id> pre;
   for (size_t i = 0; i < slots_.size(); i++) {
      const auto &s = slots_[i];
      const auto seq = static_cast<seq_id>(i);
      if (!s || s->n_past == s->toks.size()) {
         continue;
      }
      if (s->n_past < s->n_prompt) {
         pre.push_back(seq);
      }
      else {
         items.push_back(item_at(seq, s->n_past));
      }
   }

   size_t room = cfg_.n_batch - items.size();
   if (!items.empty()) {
      room = std::min<size_t>(room, cfg_.n_prefill);
   }

   std::ranges::sort(pre, {}, [&](seq_id seq) { return slots_[seq]->req; });
   for (const seq_id seq : pre) {
      const auto &s = *slots_[seq];
      const size_t end = s.n_past + std::min(room, s.n_prompt - s.n_past);
      for (size_t pos = s.n_past; pos < end; pos++) {
         items.push_back(item_at(seq, pos));
      }
      room -= end - s.n_past;
   }
   return items;
}

void scheduler::commit(const std::vector<item> &items) {
   for (const auto &it : items) {
      auto &s = slot_at(it.seq);
      if (it.pos < 0 || static_cast<size_t>(it.pos) != s.n_past || s.n_past == s.toks.size()) {
         throw std::logic_error("stale plan");
      }
      kv_.append(it.seq, 1);
      s.n_past++;
   }
   for (const auto &it : items) {
      const auto &s = slot_at(it.seq);
      if (it.out && s.n_past == s.n_prompt) {
         cache_.publish(it.seq, s.first(s.n_prompt));
      }
   }
}

bool scheduler::accept(seq_id seq, token tok, bool eog) {
   auto &s = slot_at(seq);
   if (s.n_past != s.toks.size()) {
      throw std::logic_error("slot has undecoded tokens");
   }
   s.toks.push_back(tok);
   if (!eog && s.toks.size() - s.n_prompt < s.n_gen) {
      return false;
   }
   finish(seq);
   return true;
}

bool scheduler::cancel(req_id req) {
   if (const auto it = std::ranges::find(wait_, req, &request::id); it != wait_.end()) {
      wait_.erase(it);
      return true;
   }
   const auto it = std::ranges::find_if(
      slots_, [&](const auto &s) { return s.has_value() && s->req == req; });
   if (it == slots_.end()) {
      return false;
   }
   finish(static_cast<seq_id>(it - slots_.begin()));
   return true;
}

void scheduler::finish(seq_id seq) {
   const auto &s = slot_at(seq);
   cache_.publish(seq, s.first(s.n_past));
   kv_.release(seq);
   mem_.clear(seq);
   slots_[seq].reset();
}

}
