#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>

namespace ns {

using seq_id = int32_t;
using seg_id = uint64_t;

class kv_ledger {
public:
   explicit kv_ledger(uint32_t cap) : cap_{cap} {}

   [[nodiscard]] bool admit(seq_id seq, uint32_t n_rsv, std::optional<seg_id> base = std::nullopt);
   void append(seq_id seq, uint32_t n);
   seg_id seal(seq_id seq, uint32_t n);
   seg_id split(seg_id seg, uint32_t n);
   uint32_t rebase(seq_id seq, seg_id base);
   uint32_t release(seq_id seq);
   uint32_t unpin(seg_id seg);

   uint32_t reclaimable(seg_id seg) const;
   uint32_t refs(seg_id seg) const { return seg_at(seg).refs; }
   uint32_t seg_end(seg_id seg) const;
   uint32_t base_len(seq_id seq) const;
   uint32_t seq_len(seq_id seq) const;
   uint32_t shared() const;

   uint32_t cap() const { return cap_; }
   uint32_t used() const { return used_; }
   uint32_t committed() const { return committed_; }
   uint32_t avail() const { return cap_ - committed_; }

private:
   struct seg_state {
      uint32_t len;
      uint32_t refs;
      bool pinned;
      std::optional<seg_id> up;
   };

   struct seq_state {
      uint32_t rsv;
      uint32_t used;
      std::optional<seg_id> base;
   };

   const seg_state &seg_at(seg_id seg) const;
   seg_state &seg_at(seg_id seg);
   const seq_state &seq_at(seq_id seq) const;
   seq_state &seq_at(seq_id seq);
   uint32_t reap(std::optional<seg_id> seg);

   uint32_t cap_;
   uint32_t used_ = 0;
   uint32_t committed_ = 0;
   seg_id next_ = 0;
   std::unordered_map<seg_id, seg_state> segs_;
   std::unordered_map<seq_id, seq_state> seqs_;
};

}
