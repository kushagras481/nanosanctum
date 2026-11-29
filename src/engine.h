#pragma once

#include "llama_util.h"
#include "scheduler.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace ns {

struct engine_cfg {
   uint32_t n_ctx;
   uint32_t n_slots;
   uint32_t n_batch;
   uint32_t n_prefill;
};

struct event {
   req_id req;
   token tok;
   bool eog;
   bool done;
};

class engine {
public:
   engine(llama_model *model, const engine_cfg &cfg);

   [[nodiscard]] std::optional<req_id> submit(std::vector<token> toks, uint32_t n_gen);
   std::vector<event> step();

   bool idle() const { return sched_.idle(); }
   const scheduler &sched() const { return sched_; }

private:
   const llama_vocab *vocab_;
   llama_context_ptr ctx_;
   batch_ptr batch_;
   llama_sampler_ptr smpl_;
   scheduler sched_;
};

}
