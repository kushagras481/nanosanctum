#include "llama_util.h"

#include "ggml-backend.h"

namespace ns {

namespace {

constexpr int32_t ALL_LAYERS = 999;

ggml_backend_dev_t find_gpu() {
   const auto dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
   return dev ? dev : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
}

}

llama_model_ptr load_model(const char *path) {
   auto mp = llama_model_default_params();
   mp.n_gpu_layers = ALL_LAYERS;
   llama_model_tensor_buft_override embd_on_gpu[] = {{"^token_embd\\.weight$", nullptr},
                                                     {nullptr, nullptr}};
   if (const auto dev = find_gpu()) {
      embd_on_gpu[0].buft = ggml_backend_dev_buffer_type(dev);
      mp.tensor_buft_overrides = embd_on_gpu;

      ggml_backend_dev_props props;
      ggml_backend_dev_get_props(dev, &props);
      if (!props.caps.mmap_support) {
         mp.load_mode = LLAMA_LOAD_MODE_DIRECT_IO;
      }
   }
   return llama_model_ptr{llama_model_load_from_file(path, mp)};
}

uint64_t cell_bytes(const llama_model *model) {
   if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model) ||
       llama_model_n_swa(model) > 0) {
      return 0;
   }
   const auto cp = llama_context_default_params();
   const int64_t n_head = llama_model_n_head(model);
   const int64_t n = llama_model_n_embd(model) / n_head * llama_model_n_head_kv(model);
   const uint64_t layer = ggml_row_size(cp.type_k, n) + ggml_row_size(cp.type_v, n);
   return layer * static_cast<uint64_t>(llama_model_n_layer(model));
}

llama_context_ptr make_ctx(llama_model *model, uint32_t n_ctx, uint32_t n_batch, uint32_t n_seq) {
   auto cp = llama_context_default_params();
   cp.n_ctx = n_ctx;
   cp.n_batch = n_batch;
   cp.n_seq_max = n_seq;
   cp.n_outputs_max = n_seq;
   cp.kv_unified = true;
   return llama_context_ptr{llama_init_from_model(model, cp)};
}

bool push(llama_batch_ext *b, llama_seq_id seq, llama_token tok, llama_pos pos, bool out) {
   const int32_t i = llama_batch_ext_add_token(b, seq, tok);
   if (i < 0 || !llama_batch_ext_set_pos(b, i, &pos)) {
      return false;
   }
   return !out || llama_batch_ext_set_output_logits(b, i, true);
}

std::vector<llama_token> tokenize(const llama_vocab *vocab, std::string_view txt, bool bos,
                                  bool special) {
   const auto len = static_cast<int32_t>(txt.size());
   const int32_t n = -llama_tokenize(vocab, txt.data(), len, nullptr, 0, bos, special);
   if (n <= 0) {
      return {};
   }
   std::vector<llama_token> toks(n);
   if (llama_tokenize(vocab, txt.data(), len, toks.data(), n, bos, special) != n) {
      return {};
   }
   return toks;
}

std::optional<std::string> piece(const llama_vocab *vocab, llama_token tok) {
   std::string buf(128, '\0');
   int32_t n = llama_token_to_piece(vocab, tok, buf.data(), buf.size(), 0, false);
   if (n < 0) {
      buf.resize(-n);
      n = llama_token_to_piece(vocab, tok, buf.data(), buf.size(), 0, false);
   }
   if (n < 0) {
      return std::nullopt;
   }
   buf.resize(n);
   return buf;
}

}
