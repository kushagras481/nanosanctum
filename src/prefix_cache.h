#pragma once

#include "kv_ledger.h"
#include "kv_mem.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <vector>

namespace ns {

using token = int32_t;

struct cache_stats {
   uint64_t n_hit = 0;
   uint64_t n_skip = 0;
   uint64_t n_dedup = 0;
   uint64_t n_evict = 0;
};

class prefix_cache {
public:
   prefix_cache(kv_ledger &kv, kv_mem &mem, seq_id hold_0, uint32_t n_hold);

   [[nodiscard]] std::optional<uint32_t> admit(seq_id seq, std::span<const token> toks,
                                               uint32_t n_rsv);
   uint32_t join(seq_id seq, std::span<const token> toks);
   void publish(seq_id seq, std::span<const token> toks);

   size_t n_nodes() const { return nodes_.size(); }
   uint32_t n_idle() const { return evictable(std::nullopt); }
   const cache_stats &stats() const { return stats_; }

private:
   struct hit {
      std::optional<seg_id> seg;
      uint32_t len = 0;
   };

   struct node {
      std::vector<token> toks;
      std::map<token, seg_id> kids;
      std::optional<seg_id> up;
      seq_id hold;
      uint64_t last;

      uint32_t len() const { return static_cast<uint32_t>(toks.size()); }
   };

   std::map<token, seg_id> &kids(std::optional<seg_id> seg);
   hit match(std::span<const token> toks);
   hit rebase(seq_id seq, std::span<const token> toks);
   void attach(seq_id seq, const hit &h, uint32_t from);
   std::optional<seg_id> split(seg_id seg, uint32_t n);
   std::optional<seq_id> take_hold(std::optional<seg_id> keep);
   uint32_t evictable(std::optional<seg_id> keep) const;
   bool evict_one(std::optional<seg_id> keep);
   bool make_room(uint32_t n, std::optional<seg_id> keep);

   kv_ledger &kv_;
   kv_mem &mem_;
   std::vector<seq_id> free_;
   std::map<seg_id, node> nodes_;
   std::map<token, seg_id> roots_;
   uint64_t now_ = 0;
   cache_stats stats_;
};

}
