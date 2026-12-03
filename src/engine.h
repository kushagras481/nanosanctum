#pragma once

#include "gen.h"
#include "kv_mem.h"
#include "llama_util.h"
#include "scheduler.h"

#include <cstdint>
#include <optional>
#include <unordered_set>
#include <vector>

namespace ns {

struct engine_cfg {
   uint32_t n_ctx;
   uint32_t n_slots;
   uint32_t n_batch;
   uint32_t n_prefill;
   uint32_t n_hold;
   uint64_t mem_limit = 0;
   uint64_t mem_reserve = 0;
   bool join = true;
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

class engine : public gen {
public:
   engine(llama_model *model, const engine_cfg &cfg);

   [[nodiscard]] std::optional<req_id> submit(std::vector<token> toks, uint32_t n_gen,
                                              bool ignore_eog = false) override;
   std::vector<event> step() override;
   bool cancel(req_id req) override;
   bool idle() const override { return sched_.idle(); }
   gen_stats stats() const override;

   const scheduler &sched() const { return sched_; }

private:
   const llama_vocab *vocab_;
   llama_context_ptr ctx_;
   llama_mem mem_;
   batch_ptr batch_;
   llama_sampler_ptr smpl_;
   llama_sampler_ptr no_eog_smpl_;
   std::unordered_set<req_id> no_eog_;
   scheduler sched_;
};

}
