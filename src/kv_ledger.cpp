#include "kv_ledger.h"

#include <algorithm>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace ns {

const kv_ledger::seg_state &kv_ledger::seg_at(seg_id seg) const {
   const auto it = segs_.find(seg);
   if (it == segs_.end()) {
      throw std::logic_error("unknown segment");
   }
   return it->second;
}

kv_ledger::seg_state &kv_ledger::seg_at(seg_id seg) {
   return const_cast<seg_state &>(std::as_const(*this).seg_at(seg));
}

const kv_ledger::seq_state &kv_ledger::seq_at(seq_id seq) const {
   const auto it = seqs_.find(seq);
   if (it == seqs_.end()) {
      throw std::logic_error("unknown sequence");
   }
   return it->second;
}

kv_ledger::seq_state &kv_ledger::seq_at(seq_id seq) {
   return const_cast<seq_state &>(std::as_const(*this).seq_at(seq));
}

bool kv_ledger::admit(seq_id seq, uint32_t n_rsv, std::optional<seg_id> base) {
   if (seqs_.contains(seq)) {
      throw std::logic_error("sequence already admitted");
   }
   if (n_rsv == 0) {
      throw std::logic_error("empty reservation");
   }
   seg_state *up = base ? &seg_at(*base) : nullptr;
   if (n_rsv > avail()) {
      return false;
   }
   seqs_.emplace(seq, seq_state{n_rsv, 0, base});
   if (up) {
      up->refs++;
   }
   committed_ += n_rsv;
   return true;
}

void kv_ledger::append(seq_id seq, uint32_t n) {
   auto &s = seq_at(seq);
   if (n > s.rsv - s.used) {
      throw std::logic_error("append exceeds reservation");
   }
   s.used += n;
   used_ += n;
}

seg_id kv_ledger::seal(seq_id seq, uint32_t n) {
   auto &s = seq_at(seq);
   if (n == 0 || n > s.used) {
      throw std::logic_error("invalid seal length");
   }
   const seg_id id = next_++;
   segs_.emplace(id, seg_state{n, 1, true, s.base});
   s.base = id;
   s.used -= n;
   s.rsv -= n;
   return id;
}

seg_id kv_ledger::split(seg_id seg, uint32_t n) {
   auto &tail = seg_at(seg);
   if (!tail.pinned || n == 0 || n >= tail.len) {
      throw std::logic_error("invalid split");
   }
   const seg_id id = next_++;
   segs_.emplace(id, seg_state{n, 1, true, tail.up});
   tail.up = id;
   tail.len -= n;
   return id;
}

uint32_t kv_ledger::rebase(seq_id seq, seg_id base) {
   auto &s = seq_at(seq);
   uint32_t n = 0;
   std::optional<seg_id> at = base;
   while (at != s.base) {
      if (!at) {
         throw std::logic_error("segment does not extend the current base");
      }
      const auto &g = seg_at(*at);
      n += g.len;
      at = g.up;
   }
   if (n > s.rsv) {
      throw std::logic_error("rebase exceeds reservation");
   }
   seg_at(base).refs++;
   if (s.base) {
      seg_at(*s.base).refs--;
   }
   const uint32_t n_dup = std::min(n, s.used);
   s.base = base;
   s.rsv -= n;
   s.used -= n_dup;
   committed_ -= n;
   used_ -= n_dup;
   return n;
}

uint32_t kv_ledger::release(seq_id seq) {
   const seq_state s = seq_at(seq);
   seqs_.erase(seq);
   used_ -= s.used;
   committed_ -= s.rsv;
   if (s.base) {
      seg_at(*s.base).refs--;
   }
   return s.rsv + reap(s.base);
}

uint32_t kv_ledger::unpin(seg_id seg) {
   auto &s = seg_at(seg);
   if (!s.pinned) {
      throw std::logic_error("segment not pinned");
   }
   s.pinned = false;
   return reap(seg);
}

uint32_t kv_ledger::reap(std::optional<seg_id> seg) {
   uint32_t n = 0;
   while (seg) {
      const seg_state s = seg_at(*seg);
      if (s.pinned || s.refs > 0) {
         break;
      }
      n += s.len;
      segs_.erase(*seg);
      if (s.up) {
         seg_at(*s.up).refs--;
      }
      seg = s.up;
   }
   used_ -= n;
   committed_ -= n;
   return n;
}

uint32_t kv_ledger::reclaimable(seg_id seg) const {
   const seg_state *s = &seg_at(seg);
   if (s->refs > 0) {
      return 0;
   }
   uint32_t n = s->len;
   while (s->up) {
      s = &seg_at(*s->up);
      if (s->pinned || s->refs > 1) {
         break;
      }
      n += s->len;
   }
   return n;
}

uint32_t kv_ledger::seg_end(seg_id seg) const {
   const seg_state *s = &seg_at(seg);
   uint32_t n = s->len;
   while (s->up) {
      s = &seg_at(*s->up);
      n += s->len;
   }
   return n;
}

uint32_t kv_ledger::base_len(seq_id seq) const {
   const auto &s = seq_at(seq);
   return s.base ? seg_end(*s.base) : 0;
}

uint32_t kv_ledger::seq_len(seq_id seq) const { return base_len(seq) + seq_at(seq).used; }

uint32_t kv_ledger::shared() const {
   std::unordered_set<seg_id> seen;
   uint32_t n_ref = 0;
   uint32_t n_own = 0;
   for (const auto &[seq, s] : seqs_) {
      for (auto at = s.base; at; at = seg_at(*at).up) {
         const uint32_t len = seg_at(*at).len;
         n_ref += len;
         n_own += seen.insert(*at).second ? len : 0;
      }
   }
   return n_ref - n_own;
}

}
