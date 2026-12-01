#pragma once

#include "kv_ledger.h"
#include "kv_mem.h"
#include "prefix_cache.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <vector>

namespace ns {

using req_id = uint64_t;

struct sched_cfg {
   uint32_t n_cells;
   uint32_t n_slots;
   uint32_t n_batch;
   uint32_t n_prefill;
   uint32_t n_hold;
   bool join = true;
};

struct item {
   seq_id seq;
   token tok;
   int32_t pos;
   bool out;
};

class scheduler {
public:
   scheduler(const sched_cfg &cfg, kv_mem &mem);
   scheduler(const scheduler &) = delete;
   scheduler &operator=(const scheduler &) = delete;

   [[nodiscard]] std::optional<req_id> submit(std::vector<token> toks, uint32_t n_gen);
   std::vector<item> plan();
   void commit(const std::vector<item> &items);
   [[nodiscard]] bool accept(seq_id seq, token tok, bool eog);
   bool cancel(req_id req);

   req_id req_at(seq_id seq) const;
   size_t cached_at(seq_id seq) const { return slot_at(seq).n_cached; }
   size_t n_waiting() const { return wait_.size(); }
   size_t n_active() const;
   bool idle() const { return wait_.empty() && n_active() == 0; }
   const kv_ledger &ledger() const { return kv_; }
   const prefix_cache &cache() const { return cache_; }

private:
   struct request {
      req_id id;
      std::vector<token> toks;
      uint32_t n_gen;
      uint32_t n_rsv;
   };

   struct slot {
      req_id req;
      std::vector<token> toks;
      size_t n_prompt;
      size_t n_past;
      size_t n_cached;
      uint32_t n_gen;

      std::span<const token> first(size_t n) const { return std::span{toks}.first(n); }
   };

   const slot &slot_at(seq_id seq) const;
   slot &slot_at(seq_id seq);
   item item_at(seq_id seq, size_t pos) const;
   void join();
   void admit();
   void finish(seq_id seq);

   sched_cfg cfg_;
   kv_mem &mem_;
   kv_ledger kv_;
   prefix_cache cache_;
   req_id next_ = 0;
   std::deque<request> wait_;
   std::vector<std::optional<slot>> slots_;
};

}
