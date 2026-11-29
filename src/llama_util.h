#pragma once

#include "llama-cpp.h"
#include "llama.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ns {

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

llama_model_ptr load_model(const char *path);
uint64_t cell_bytes(const llama_model *model);
llama_context_ptr make_ctx(llama_model *model, uint32_t n_ctx, uint32_t n_batch, uint32_t n_seq);
bool push(llama_batch_ext *b, llama_seq_id seq, llama_token tok, llama_pos pos, bool out);
std::vector<llama_token> tokenize(const llama_vocab *vocab, std::string_view txt, bool bos = true,
                                  bool special = true);
std::optional<std::string> piece(const llama_vocab *vocab, llama_token tok);

}
