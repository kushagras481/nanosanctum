#include "prefix_cache.h"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <utility>

namespace ns {

prefix_cache::prefix_cache(kv_ledger &kv, kv_mem &mem, seq_id hold_0, uint32_t n_hold)
    : kv_{kv}, mem_{mem} {
   free_.reserve(n_hold);
   for (uint32_t i = n_hold; i > 0; i--) {
      free_.push_back(hold_0 + static_cast<seq_id>(i - 1));
   }
}

std::map<token, seg_id> &prefix_cache::kids(std::optional<seg_id> seg) {
   return seg ? nodes_.at(*seg).kids : roots_;
}

prefix_cache::hit prefix_cache::match(std::span<const token> toks) {
   now_++;
   hit h;
   while (h.len < toks.size()) {
      const auto &next = kids(h.seg);
      const auto it = next.find(toks[h.len]);
      if (it == next.end()) {
         break;
      }
      std::optional<seg_id> seg = it->second;
      const auto &have = nodes_.at(*seg).toks;
      const auto diff = std::ranges::mismatch(have, toks.subspan(h.len));
      const auto n_eq = static_cast<uint32_t>(diff.in1 - have.begin());
      if (n_eq < have.size()) {
         seg = split(*seg, n_eq);
         if (!seg) {
            break;
         }
      }
      nodes_.at(*seg).last = now_;
      h = {seg, h.len + n_eq};
   }
   return h;
}

std::optional<seg_id> prefix_cache::split(seg_id seg, uint32_t n) {
   const auto hold = take_hold(seg);
   if (!hold) {
      return std::nullopt;
   }
   auto &tail = nodes_.at(seg);
   const seg_id id = kv_.split(seg, n);
   mem_.copy(tail.hold, *hold, 0, kv_.seg_end(id));

   const auto mid = tail.toks.begin() + n;
   node head{{tail.toks.begin(), mid}, {{*mid, seg}}, tail.up, *hold, tail.last};
   kids(tail.up)[head.toks.front()] = id;
   tail.toks.erase(tail.toks.begin(), mid);
   tail.up = id;
   nodes_.emplace(id, std::move(head));
   return id;
}

void prefix_cache::attach(seq_id seq, const hit &h, uint32_t from) {
   if (h.len > from) {
      mem_.copy(nodes_.at(*h.seg).hold, seq, from, h.len);
   }
}

std::optional<uint32_t> prefix_cache::admit(seq_id seq, std::span<const token> toks,
                                            uint32_t n_rsv) {
   if (n_rsv <= toks.size()) {
      throw std::logic_error("reservation leaves nothing to decode");
   }
   const hit h = match(toks);
   const uint32_t n = n_rsv - h.len;
   if (!make_room(n, h.seg)) {
      return std::nullopt;
   }
   if (!kv_.admit(seq, n, h.seg)) {
      throw std::logic_error("admission failed after making room");
   }
   attach(seq, h, 0);
   stats_.n_hit += h.len;
   return h.len;
}

prefix_cache::hit prefix_cache::rebase(seq_id seq, std::span<const token> toks) {
   const hit h = match(toks);
   const uint32_t from = kv_.base_len(seq);
   if (h.len < from) {
      throw std::logic_error("active prefix missing from cache");
   }
   if (h.len > from) {
      const uint32_t n_seen = kv_.seq_len(seq);
      kv_.rebase(seq, *h.seg);
      mem_.remove(seq, from, h.len);
      attach(seq, h, from);
      stats_.n_dedup += std::min(h.len, n_seen) - from;
      stats_.n_skip += h.len - std::min(h.len, n_seen);
   }
   return h;
}

uint32_t prefix_cache::join(seq_id seq, std::span<const token> toks) {
   return rebase(seq, toks).len;
}

void prefix_cache::publish(seq_id seq, std::span<const token> toks) {
   if (toks.size() != kv_.seq_len(seq)) {
      throw std::logic_error("published tokens do not match the sequence");
   }
   const hit h = rebase(seq, toks);
   const auto rest = toks.subspan(h.len);
   if (rest.empty()) {
      return;
   }
   const auto hold = take_hold(std::nullopt);
   if (!hold) {
      return;
   }
   if (kids(h.seg).contains(rest.front())) {
      throw std::logic_error("published tokens overlap a cached segment");
   }
   const auto end = static_cast<uint32_t>(toks.size());
   const seg_id seg = kv_.seal(seq, end - h.len);
   mem_.copy(seq, *hold, 0, end);
   kids(h.seg).emplace(rest.front(), seg);
   nodes_.emplace(seg, node{{rest.begin(), rest.end()}, {}, h.seg, *hold, now_});
}

std::optional<seq_id> prefix_cache::take_hold(std::optional<seg_id> keep) {
   if (free_.empty() && !evict_one(keep)) {
      return std::nullopt;
   }
   const seq_id hold = free_.back();
   free_.pop_back();
   return hold;
}

uint32_t prefix_cache::evictable(std::optional<seg_id> keep) const {
   std::set<seg_id> held;
   for (const auto &[seg, n] : nodes_) {
      if (seg != keep && kv_.refs(seg) == n.kids.size()) {
         continue;
      }
      std::optional<seg_id> at = seg;
      while (at && held.insert(*at).second) {
         at = nodes_.at(*at).up;
      }
   }
   uint32_t cnt = 0;
   for (const auto &[seg, n] : nodes_) {
      cnt += held.contains(seg) ? 0 : n.len();
   }
   return cnt;
}

bool prefix_cache::evict_one(std::optional<seg_id> keep) {
   auto lru = nodes_.end();
   for (auto it = nodes_.begin(); it != nodes_.end(); ++it) {
      if (it->first == keep || kv_.refs(it->first) > 0) {
         continue;
      }
      if (lru == nodes_.end() || it->second.last < lru->second.last) {
         lru = it;
      }
   }
   if (lru == nodes_.end()) {
      return false;
   }
   const auto &[seg, n] = *lru;
   stats_.n_evict += n.len();
   mem_.clear(n.hold);
   kv_.unpin(seg);
   kids(n.up).erase(n.toks.front());
   free_.push_back(n.hold);
   nodes_.erase(lru);
   return true;
}

bool prefix_cache::make_room(uint32_t n, std::optional<seg_id> keep) {
   if (n > kv_.avail() && n > kv_.avail() + evictable(keep)) {
      return false;
   }
   while (n > kv_.avail()) {
      if (!evict_one(keep)) {
         throw std::logic_error("evictable cells not found");
      }
   }
   return true;
}

}
