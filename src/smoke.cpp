#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t N_CTX = 4096;
constexpr uint32_t N_BATCH = 512;
constexpr uint32_t N_SEQ = 4;
constexpr int32_t ALL_LAYERS = 999;

struct batch_del {
   void operator()(llama_batch_ext *b) const { llama_batch_ext_free(b); }
};

using batch_ptr = std::unique_ptr<llama_batch_ext, batch_del>;

struct backend {
   backend() { llama_backend_init(); }
   ~backend() { llama_backend_free(); }
   backend(const backend &) = delete;
   backend &operator=(const backend &) = delete;
};

bool push(llama_batch_ext *b, llama_seq_id seq, llama_token tok, llama_pos pos, bool out) {
   const int32_t i = llama_batch_ext_add_token(b, seq, tok);
   if (i < 0 || !llama_batch_ext_set_pos(b, i, &pos)) {
      return false;
   }
   return !out || llama_batch_ext_set_output_logits(b, i, true);
}

std::vector<llama_token> tokenize(const llama_vocab *vocab, std::string_view txt) {
   const auto len = static_cast<int32_t>(txt.size());
   const int32_t n = -llama_tokenize(vocab, txt.data(), len, nullptr, 0, true, true);
   if (n <= 0) {
      return {};
   }
   std::vector<llama_token> toks(n);
   if (llama_tokenize(vocab, txt.data(), len, toks.data(), n, true, true) != n) {
      return {};
   }
   return toks;
}

bool print_tok(const llama_vocab *vocab, llama_token tok) {
   std::string buf(128, '\0');
   int32_t n = llama_token_to_piece(vocab, tok, buf.data(), buf.size(), 0, false);
   if (n < 0) {
      buf.resize(-n);
      n = llama_token_to_piece(vocab, tok, buf.data(), buf.size(), 0, false);
   }
   if (n < 0) {
      return false;
   }
   std::fwrite(buf.data(), 1, n, stdout);
   std::fflush(stdout);
   return true;
}

int decode(llama_context *ctx, llama_batch_ext *b) {
   const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
   if (rc != 0) {
      std::fprintf(stderr, "decode failed: %d\n", rc);
   }
   return rc;
}

bool prefill(llama_context *ctx, llama_batch_ext *b, const std::vector<llama_token> &toks) {
   const size_t n_batch = llama_n_batch(ctx);
   size_t off = 0;
   while (off < toks.size()) {
      const size_t end = std::min(off + n_batch, toks.size());
      llama_batch_ext_clear(b);
      while (off < end) {
         const bool last = off + 1 == toks.size();
         if (!push(b, 0, toks[off], static_cast<llama_pos>(off), last)) {
            std::fprintf(stderr, "batch rejected token %zu\n", off);
            return false;
         }
         off++;
      }
      if (decode(ctx, b) != 0) {
         return false;
      }
   }
   return true;
}

bool parse_n(std::string_view s, uint32_t &n) {
   const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
   return ec == std::errc{} && end == s.data() + s.size() && n > 0;
}

}

int main(int argc, char **argv) {
   uint32_t n_gen = 64;
   if (argc < 3 || argc > 4 || (argc == 4 && !parse_n(argv[3], n_gen))) {
      std::fprintf(stderr, "usage: %s <model.gguf> <prompt> [n_gen]\n", argv[0]);
      return 2;
   }

   const backend be;

   auto mp = llama_model_default_params();
   mp.n_gpu_layers = ALL_LAYERS;
   const llama_model_ptr model{llama_model_load_from_file(argv[1], mp)};
   if (!model) {
      std::fprintf(stderr, "failed to load %s\n", argv[1]);
      return 1;
   }

   const llama_vocab *vocab = llama_model_get_vocab(model.get());
   const auto toks = tokenize(vocab, argv[2]);
   if (toks.empty()) {
      std::fprintf(stderr, "failed to tokenize prompt\n");
      return 1;
   }

   auto cp = llama_context_default_params();
   cp.n_ctx = N_CTX;
   cp.n_batch = N_BATCH;
   cp.n_seq_max = N_SEQ;
   cp.kv_unified = true;
   const llama_context_ptr ctx{llama_init_from_model(model.get(), cp)};
   if (!ctx) {
      std::fprintf(stderr, "failed to create context\n");
      return 1;
   }

   const uint64_t n_need = static_cast<uint64_t>(toks.size()) + n_gen - 1;
   if (n_need > llama_n_ctx_seq(ctx.get())) {
      std::fprintf(stderr, "need %llu cells, have %u\n", static_cast<unsigned long long>(n_need),
                   llama_n_ctx_seq(ctx.get()));
      return 1;
   }

   const batch_ptr batch{llama_batch_ext_init(ctx.get())};
   const llama_sampler_ptr smpl{llama_sampler_chain_init(llama_sampler_chain_default_params())};
   if (!batch || !smpl) {
      std::fprintf(stderr, "failed to create batch or sampler\n");
      return 1;
   }
   llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());

   if (!prefill(ctx.get(), batch.get(), toks)) {
      return 1;
   }

   auto pos = static_cast<llama_pos>(toks.size());
   uint32_t n_out = 0;
   while (n_out < n_gen) {
      const llama_token tok = llama_sampler_sample(smpl.get(), ctx.get(), -1);
      if (llama_vocab_is_eog(vocab, tok)) {
         break;
      }
      if (!print_tok(vocab, tok)) {
         std::fprintf(stderr, "failed to render token %d\n", tok);
         return 1;
      }
      n_out++;
      if (n_out == n_gen) {
         break;
      }
      llama_batch_ext_clear(batch.get());
      if (!push(batch.get(), 0, tok, pos, true) || decode(ctx.get(), batch.get()) != 0) {
         return 1;
      }
      pos++;
   }

   std::printf("\n");
   std::fprintf(stderr, "prompt=%zu generated=%u weights_mib=%.1f\n", toks.size(), n_out,
                static_cast<double>(llama_model_size(model.get())) / (1024.0 * 1024.0));
   return 0;
}
