#include "llama_util.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t N_BATCH = 512;
constexpr uint32_t N_SEQ = 4;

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
         if (!ns::push(b, 0, toks[off], static_cast<llama_pos>(off), last)) {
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
   uint32_t n_ctx = 4096;
   if (argc < 3 || argc > 5 || (argc > 3 && !parse_n(argv[3], n_gen)) ||
       (argc > 4 && !parse_n(argv[4], n_ctx))) {
      std::fprintf(stderr, "usage: %s <model.gguf> <prompt> [n_gen] [n_ctx]\n", argv[0]);
      return 2;
   }

   const ns::backend be;

   const auto model = ns::load_model(argv[1]);
   if (!model) {
      std::fprintf(stderr, "failed to load %s\n", argv[1]);
      return 1;
   }

   const llama_vocab *vocab = llama_model_get_vocab(model.get());
   const auto toks = ns::tokenize(vocab, argv[2]);
   if (toks.empty()) {
      std::fprintf(stderr, "failed to tokenize prompt\n");
      return 1;
   }

   const auto ctx = ns::make_ctx(model.get(), n_ctx, N_BATCH, N_SEQ);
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

   const ns::batch_ptr batch{llama_batch_ext_init(ctx.get())};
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
      const auto txt = ns::piece(vocab, tok);
      if (!txt) {
         std::fprintf(stderr, "failed to render token %d\n", tok);
         return 1;
      }
      std::fwrite(txt->data(), 1, txt->size(), stdout);
      std::fflush(stdout);
      n_out++;
      if (n_out == n_gen) {
         break;
      }
      llama_batch_ext_clear(batch.get());
      if (!ns::push(batch.get(), 0, tok, pos, true) || decode(ctx.get(), batch.get()) != 0) {
         return 1;
      }
      pos++;
   }

   std::printf("\n");
   std::fprintf(stderr, "prompt=%zu generated=%u weights_mib=%.1f\n", toks.size(), n_out,
                static_cast<double>(llama_model_size(model.get())) / (1024.0 * 1024.0));
   return 0;
}
