#pragma once

#include "check.h"
#include "kv_mem.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

class fake_mem : public ns::kv_mem {
public:
   explicit fake_mem(size_t cap) : cap_{cap} {}

   void copy(ns::seq_id src, ns::seq_id dst, uint32_t p0, uint32_t p1) override {
      CHECK(src != dst && p0 < p1);
      const auto &from = seqs_[src];
      auto &to = seqs_[dst];
      for (uint32_t p = p0; p < p1; p++) {
         CHECK(from.contains(p));
         CHECK(to.emplace(p, from.at(p)).second);
         cells_.at(from.at(p)).refs++;
      }
   }

   void remove(ns::seq_id seq, uint32_t p0, uint32_t p1) override {
      auto &s = seqs_[seq];
      auto it = s.lower_bound(p0);
      while (it != s.end() && it->first < p1) {
         if (--cells_.at(it->second).refs == 0) {
            cells_.erase(it->second);
         }
         it = s.erase(it);
      }
   }

   void clear(ns::seq_id seq) override { remove(seq, 0, UINT32_MAX); }

   void decode(ns::seq_id seq, uint32_t pos, int32_t tok) {
      auto &s = seqs_[seq];
      CHECK(s.size() == pos && (s.empty() || s.rbegin()->first + 1 == pos));
      CHECK(cells_.size() < cap_);
      cells_.emplace(next_, cell{tok, 1});
      s.emplace(pos, next_++);
   }

   std::vector<int32_t> read(ns::seq_id seq) const {
      std::vector<int32_t> toks;
      if (const auto it = seqs_.find(seq); it != seqs_.end()) {
         for (const auto &[pos, id] : it->second) {
            CHECK(pos == toks.size());
            toks.push_back(cells_.at(id).tok);
         }
      }
      return toks;
   }

   size_t used() const { return cells_.size(); }

private:
   struct cell {
      int32_t tok;
      uint32_t refs;
   };

   size_t cap_;
   uint64_t next_ = 0;
   std::map<uint64_t, cell> cells_;
   std::map<ns::seq_id, std::map<uint32_t, uint64_t>> seqs_;
};
