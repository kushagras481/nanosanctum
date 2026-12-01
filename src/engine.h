#pragma once

#include "kv_mem.h"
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
   uint32_t n_hold;
   bool ignore_eog = false;
   uint64_t mem_limit = 0;
   uint64_t mem_reserve = 0;
   bool join = true;
};

struct event {
   req_id req;
   token tok;
   bool eog;
   bool done;
};

class llama_mem : public kv_mem {
public:
   explicit llama_mem(llama_context *ctx) : mem_{llama_get_memory(ctx)} {}

   void copy(seq_id src, seq_id dst, uint32_t p0, uint32_t p1) override;
   void remove(seq_id seq, uint32_t p0, uint32_t p1) override;
   void clear(seq_id seq) override;

private:
   llama_memory_t mem_;
};

class engine {
public:
   engine(llama_model *model, const engine_cfg &cfg);

   [[nodiscard]] std::optional<req_id> submit(std::vector<token> toks, uint32_t n_gen);
   std::vector<event> step();
   bool cancel(req_id req) { return sched_.cancel(req); }

   bool idle() const { return sched_.idle(); }
   const scheduler &sched() const { return sched_; }

private:
   const llama_vocab *vocab_;
   bool ignore_eog_;
   llama_context_ptr ctx_;
   llama_mem mem_;
   batch_ptr batch_;
   llama_sampler_ptr smpl_;
   scheduler sched_;
};

}
