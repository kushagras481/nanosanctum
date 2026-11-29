#include "check.h"
#include "fake_mem.h"
#include "prefix_cache.h"

#include <numeric>
#include <optional>
#include <span>
#include <vector>

namespace {

using toks = std::vector<ns::token>;

constexpr ns::seq_id HOLD = 8;

toks seq_from(ns::token start, size_t n) {
   toks t(n);
   std::iota(t.begin(), t.end(), start);
   return t;
}

toks cat(toks a, const toks &b) {
   a.insert(a.end(), b.begin(), b.end());
   return a;
}

struct rig {
   ns::kv_ledger kv;
   fake_mem mem;
   ns::prefix_cache cache;

   rig(uint32_t cap, uint32_t n_hold) : kv{cap}, mem{cap}, cache{kv, mem, HOLD, n_hold} {}

   std::optional<uint32_t> admit(ns::seq_id seq, const toks &t, uint32_t n_rsv) {
      const auto n = cache.admit(seq, std::span{t}.first(t.size() - 1), n_rsv);
      check();
      return n;
   }

   void decode(ns::seq_id seq, const toks &t, size_t end) {
      for (size_t pos = kv.seq_len(seq); pos < end; pos++) {
         mem.decode(seq, static_cast<uint32_t>(pos), t[pos]);
         kv.append(seq, 1);
      }
      check();
   }

   void finish(ns::seq_id seq) {
      kv.release(seq);
      mem.clear(seq);
      check();
   }

   uint32_t turn(ns::seq_id seq, const toks &t) {
      const auto n = admit(seq, t, static_cast<uint32_t>(t.size()));
      CHECK(n);
      decode(seq, t, t.size());
      cache.publish(seq, t);
      CHECK(mem.read(seq) == t);
      finish(seq);
      return *n;
   }

   void check() const { CHECK(mem.used() == kv.used()); }
};

void test_partial_reuse() {
   rig r{100, 8};
   const auto a = seq_from(0, 20);
   CHECK(r.turn(0, a) == 0);
   CHECK(r.kv.used() == 20 && r.cache.n_nodes() == 1);

   const auto b = cat(seq_from(0, 12), seq_from(500, 5));
   CHECK(r.admit(1, b, 25) == 12u);
   CHECK(r.mem.read(1) == seq_from(0, 12));
   CHECK(r.kv.used() == 20 && r.kv.committed() == 33);
   CHECK(r.cache.n_nodes() == 2);
   r.decode(1, b, b.size());
   CHECK(r.mem.read(1) == b);
   r.finish(1);

   CHECK(r.turn(2, cat(a, seq_from(700, 4))) == 20);
   CHECK(r.turn(2, a) == 19);
   CHECK(r.kv.used() == 24);
}

void test_lru() {
   rig r{40, 8};
   const auto a = seq_from(0, 10);
   const auto b = seq_from(100, 10);
   const auto c = seq_from(200, 10);
   r.turn(0, a);
   r.turn(0, b);
   r.turn(0, c);
   CHECK(r.admit(0, cat(a, {900}), 11) == 10u);
   r.finish(0);

   CHECK(r.admit(1, seq_from(300, 5), 15) == 0u);
   CHECK(r.cache.stats().n_evict == 10);
   CHECK(r.admit(2, cat(a, {900}), 11) == 10u);
   CHECK(r.admit(3, cat(c, {900}), 11) == 10u);
   CHECK(!r.admit(4, cat(b, {900}), 11));
}

void test_keeps_matched_prefix() {
   rig r{30, 8};
   const auto a = seq_from(0, 20);
   r.turn(0, a);
   r.turn(0, seq_from(100, 10));
   CHECK(r.admit(1, cat(a, {900}), 30) == 20u);
   CHECK(r.cache.stats().n_evict == 10 && r.cache.n_nodes() == 1);
}

void test_impossible_request_keeps_cache() {
   rig r{40, 8};
   const auto a = seq_from(0, 10);
   r.turn(0, a);
   CHECK(r.admit(0, seq_from(100, 5), 25) == 0u);
   CHECK(!r.admit(1, seq_from(200, 5), 16));
   CHECK(r.cache.stats().n_evict == 0);
   CHECK(r.admit(1, seq_from(200, 5), 15) == 0u);
   CHECK(r.cache.stats().n_evict == 10 && r.kv.avail() == 0);
}

void test_active_prefix_is_not_evicted() {
   rig r{40, 8};
   const auto a = seq_from(0, 10);
   const auto b = cat(a, seq_from(100, 10));
   r.turn(0, a);
   r.turn(0, b);
   r.turn(0, seq_from(300, 10));
   CHECK(r.admit(0, cat(a, {900}), 11) == 10u);
   CHECK(!r.admit(1, seq_from(200, 5), 30));
   CHECK(r.admit(1, seq_from(200, 5), 29) == 0u);
   CHECK(r.cache.n_nodes() == 1);
   CHECK(r.mem.read(0) == a);

   r.finish(0);
   r.finish(1);
   CHECK(r.admit(1, seq_from(200, 5), 40) == 0u);
   CHECK(r.cache.n_nodes() == 0 && r.kv.used() == 0);
}

void test_hold_limits() {
   rig off{40, 0};
   CHECK(off.turn(0, seq_from(0, 10)) == 0);
   CHECK(off.turn(0, seq_from(0, 10)) == 0);
   CHECK(off.kv.used() == 0 && off.cache.n_nodes() == 0);

   rig r{100, 1};
   const auto a = seq_from(0, 10);
   const auto mix = cat(seq_from(0, 5), seq_from(500, 5));
   r.turn(0, a);
   CHECK(r.admit(0, mix, 10) == 0u);
   CHECK(r.cache.n_nodes() == 1 && r.cache.stats().n_evict == 0);
   r.finish(0);
   CHECK(r.turn(0, mix) == 0);
   CHECK(r.cache.n_nodes() == 1 && r.cache.stats().n_evict == 10);
   CHECK(r.turn(0, cat(mix, {1})) == 10);

   CHECK(r.admit(1, cat(mix, {1, 2}), 12) == 10u);
   CHECK(r.kv.used() == 10 && r.cache.n_nodes() == 1);
}

void test_join() {
   rig r{100, 8};
   const auto sys = seq_from(0, 20);
   const auto a = cat(sys, {500});
   const auto b = cat(sys, {600, 601});
   CHECK(r.admit(0, a, 25) == 0u);
   CHECK(r.admit(1, b, 30) == 0u);
   r.decode(0, a, a.size());
   r.decode(1, b, 8);
   CHECK(r.kv.used() == 29);
   r.cache.publish(0, a);

   CHECK(r.cache.join(1, std::span{b}.first(b.size() - 1)) == 20);
   r.check();
   CHECK(r.mem.read(1) == sys);
   CHECK(r.kv.used() == 21 && r.kv.committed() == 35);
   CHECK(r.cache.stats().n_dedup == 8 && r.cache.stats().n_skip == 12);
   r.decode(1, b, b.size());
   CHECK(r.mem.read(0) == a && r.mem.read(1) == b);

   CHECK(throws([&] { r.cache.publish(1, sys); }));
   CHECK(throws([&] { (void)r.cache.admit(2, sys, 20); }));
}

}

int main() {
   test_partial_reuse();
   test_lru();
   test_keeps_matched_prefix();
   test_impossible_request_keeps_cache();
   test_active_prefix_is_not_evicted();
   test_hold_limits();
   test_join();
   return 0;
}
