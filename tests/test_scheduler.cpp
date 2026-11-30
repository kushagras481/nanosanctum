#include "check.h"
#include "fake_mem.h"
#include "scheduler.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace {

using toks = std::vector<ns::token>;

void decode(ns::scheduler &s, fake_mem &m, const std::vector<ns::item> &items) {
   for (const auto &it : items) {
      m.decode(it.seq, static_cast<uint32_t>(it.pos), it.tok);
   }
   s.commit(items);
   CHECK(m.used() == s.ledger().used());
}

size_t finish_all(ns::scheduler &s, fake_mem &m) {
   size_t n = 0;
   while (!s.idle()) {
      const auto items = s.plan();
      CHECK(!items.empty());
      decode(s, m, items);
      n += items.size();
      for (const auto &it : items) {
         if (it.out) {
            (void)s.accept(it.seq, 7, false);
         }
      }
   }
   CHECK(m.used() == s.ledger().used() && s.ledger().used() == s.ledger().committed());
   return n;
}

void test_limits() {
   fake_mem m{16};
   CHECK(throws([&] { ns::scheduler s({16, 4, 3, 1, 0}, m); }));
   CHECK(throws([&] { ns::scheduler s({16, 4, 8, 0, 0}, m); }));

   ns::scheduler s({16, 2, 8, 4, 0}, m);
   CHECK(!s.submit({}, 1));
   CHECK(!s.submit(toks(4, 1), 0));
   CHECK(!s.submit(toks(10, 1), 8));
   CHECK(!s.submit(toks(1, 1), UINT32_MAX));
   CHECK(s.idle());
   CHECK(s.submit(toks(10, 1), 7));
   (void)s.plan();
   CHECK(s.ledger().avail() == 0);
   finish_all(s, m);
   CHECK(m.used() == 0);
}

void test_decode_before_capped_prefill() {
   fake_mem m{64};
   ns::scheduler s({64, 2, 8, 3, 0}, m);
   CHECK(s.submit(toks(2, 1), 8));
   decode(s, m, s.plan());
   CHECK(!s.accept(0, 9, false));

   CHECK(s.submit(toks(10, 2), 1));
   const auto items = s.plan();
   CHECK(items.size() == 4);
   CHECK(items[0].seq == 0 && items[0].tok == 9 && items[0].pos == 2 && items[0].out);
   for (size_t i = 1; i < items.size(); i++) {
      CHECK(items[i].seq == 1 && items[i].pos == static_cast<int32_t>(i - 1) && !items[i].out);
   }
   decode(s, m, items);
   CHECK(s.accept(0, 9, true));

   CHECK(s.plan().size() == 7);
   finish_all(s, m);
}

void test_fifo_admission() {
   fake_mem m{20};
   ns::scheduler s({20, 3, 8, 8, 0}, m);
   const auto a = s.submit(toks(10, 1), 1);
   const auto b = s.submit(toks(15, 1), 1);
   const auto c = s.submit(toks(2, 1), 1);
   CHECK(a && b && c);
   (void)s.plan();
   CHECK(s.n_active() == 1 && s.n_waiting() == 2);
   CHECK(s.req_at(0) == *a);
   finish_all(s, m);
}

void test_failed_decode_and_misuse() {
   fake_mem m{32};
   ns::scheduler s({32, 2, 8, 4, 0}, m);
   CHECK(s.submit(toks(4, 1), 2));
   const auto items = s.plan();
   CHECK(s.ledger().used() == 0);
   CHECK(s.plan().size() == items.size());
   CHECK(throws([&] { (void)s.accept(0, 1, false); }));
   CHECK(throws([&] { (void)s.accept(1, 1, false); }));
   decode(s, m, items);
   CHECK(throws([&] { s.commit(items); }));
   CHECK(s.ledger().used() == 4);
   CHECK(s.plan().empty());
   CHECK(!s.accept(0, 1, false));
   finish_all(s, m);
}

void test_next_turn_reuses_reply() {
   fake_mem m{64};
   ns::scheduler s({64, 2, 8, 8, 8}, m);
   toks t(10);
   std::iota(t.begin(), t.end(), 100);
   CHECK(s.submit(t, 5));
   CHECK(finish_all(s, m) == 14);
   CHECK(s.ledger().used() == 14);

   t.insert(t.end(), 5, 7);
   t.insert(t.end(), {200, 201});
   CHECK(s.submit(t, 1));
   const auto items = s.plan();
   CHECK(items.size() == 3 && items.front().pos == 14);
   CHECK(finish_all(s, m) == 3);
   CHECK(s.cache().stats().n_hit == 14);
}

void test_concurrent_start_shares_prefix(bool join) {
   for (const uint32_t n_hold : {0u, 16u}) {
      fake_mem m{200};
      ns::scheduler s({200, 4, 8, 8, n_hold, join}, m);
      for (ns::token id = 0; id < 4; id++) {
         toks t(20);
         std::iota(t.begin(), t.end(), 100);
         t.push_back(id);
         CHECK(s.submit(t, 3));
      }
      const size_t n = finish_all(s, m);
      if (n_hold == 0) {
         CHECK(n == 92 && m.used() == 0);
      }
      else if (join) {
         CHECK(n == 35 && m.used() == 32);
         CHECK(s.cache().stats().n_skip == 57 && s.cache().stats().n_dedup == 3);
      }
      else {
         CHECK(n == 92 && m.used() == 32);
         CHECK(s.cache().stats().n_skip == 0 && s.cache().stats().n_dedup == 60);
      }
   }
}

struct track {
   toks want;
   size_t n_prompt;
   bool started = false;
   uint32_t n_gen;
   uint32_t stop;
   uint32_t n_out = 0;
   size_t n_seen = 0;
   bool done = false;
};

struct coverage {
   uint32_t n_mem_wait = 0;
   uint32_t n_early = 0;
   uint32_t n_capped = 0;
   uint32_t n_full = 0;
   ns::cache_stats cache;
};

toks pick_prompt(std::mt19937 &rng, const std::vector<toks> &past) {
   toks p;
   if (!past.empty() && rng() % 4 != 0) {
      const auto &h = past[rng() % past.size()];
      const size_t n = rng() % 2 == 0 ? h.size() : rng() % (h.size() + 1);
      p.assign(h.begin(), h.begin() + std::min<size_t>(n, 40));
   }
   size_t n_new = rng() % 11;
   if (p.empty()) {
      n_new = 1 + rng() % 50;
   }
   while (n_new-- > 0) {
      p.push_back(static_cast<ns::token>(rng() % 3));
   }
   return p;
}

void fuzz(uint32_t seed, uint32_t n_hold, bool join, coverage &cov) {
   std::mt19937 rng{seed};
   const uint32_t n_batch = 4 + rng() % 13;
   const uint32_t n_prefill = 1 + rng() % 8;
   const ns::sched_cfg cfg{96, 4, n_batch, n_prefill, n_hold, join};
   fake_mem m{cfg.n_cells};
   ns::scheduler s{cfg, m};
   std::map<ns::req_id, track> reqs;
   std::vector<toks> past;
   uint32_t n_left = 60;
   uint32_t n_steps = 0;
   ns::req_id n_started = 0;

   while (n_left > 0 || !s.idle()) {
      CHECK(++n_steps < 20000);
      if (n_left > 0 && rng() % 3 == 0) {
         const toks p = pick_prompt(rng, past);
         past.push_back(p);
         const uint32_t n_gen = 1 + rng() % 40;
         const uint32_t stop = rng() % 60;
         const auto id = s.submit(p, n_gen);
         CHECK(id);
         reqs.emplace(*id, track{p, p.size(), false, n_gen, stop});
         n_left--;
      }

      if (rng() % 4 == 0) {
         (void)s.plan();
      }
      const auto items = s.plan();
      CHECK(m.used() == s.ledger().used());
      CHECK(s.cache().n_nodes() <= n_hold);
      CHECK(items.empty() == s.idle());
      CHECK(items.size() <= cfg.n_batch);
      cov.n_mem_wait += s.n_waiting() > 0 && s.n_active() < cfg.n_slots;
      cov.n_full += items.size() == cfg.n_batch;

      std::set<ns::req_id> dec;
      for (const auto &[id, t] : reqs) {
         if (t.n_out > 0 && !t.done) {
            dec.insert(id);
         }
      }
      const size_t n_dec = dec.size();
      size_t n_pre = 0;
      for (size_t i = 0; i < items.size(); i++) {
         const auto &it = items[i];
         const auto id = s.req_at(it.seq);
         auto &t = reqs.at(id);
         CHECK(!t.done);
         if (i < n_dec) {
            CHECK(dec.erase(id) == 1);
         }
         else {
            CHECK(t.n_out == 0);
            n_pre++;
         }
         const bool fresh = !t.started;
         if (fresh) {
            CHECK(id == n_started);
            n_started++;
            t.started = true;
         }
         if (static_cast<size_t>(it.pos) > t.n_seen) {
            CHECK(n_hold > 0 && t.n_out == 0 && static_cast<size_t>(it.pos) < t.n_prompt);
            CHECK(join || fresh);
            t.n_seen = it.pos;
         }
         CHECK(static_cast<size_t>(it.pos) == t.n_seen && it.tok == t.want[t.n_seen]);
         t.n_seen++;
         CHECK(it.out == (t.n_seen == t.want.size()));
      }
      CHECK(dec.empty());
      CHECK(n_dec == 0 || n_pre <= cfg.n_prefill);
      cov.n_capped += n_dec > 0 && n_pre == cfg.n_prefill && items.size() < cfg.n_batch;

      decode(s, m, items);
      for (const auto &it : items) {
         CHECK(!it.out || m.read(it.seq) == reqs.at(s.req_at(it.seq)).want);
      }
      for (const auto &it : items) {
         if (!it.out) {
            continue;
         }
         auto &t = reqs.at(s.req_at(it.seq));
         const bool eog = t.n_out == t.stop;
         const auto tok = static_cast<ns::token>(rng() % 3);
         t.n_out++;
         t.want.push_back(tok);
         t.done = eog || t.n_out == t.n_gen;
         cov.n_early += eog && t.n_out < t.n_gen;
         CHECK(s.accept(it.seq, tok, eog) == t.done);
         CHECK(m.used() == s.ledger().used());
         if (t.done) {
            past.push_back(t.want);
         }
      }
   }

   for (const auto &[id, t] : reqs) {
      CHECK(t.done);
   }
   CHECK(s.ledger().used() == s.ledger().committed());
   CHECK(n_hold > 0 || s.ledger().used() == 0);
   CHECK(s.submit(toks(cfg.n_cells, 999), 1));
   CHECK(finish_all(s, m) == cfg.n_cells);

   const auto &st = s.cache().stats();
   cov.cache.n_hit += st.n_hit;
   cov.cache.n_skip += st.n_skip;
   cov.cache.n_dedup += st.n_dedup;
   cov.cache.n_evict += st.n_evict;
}

}

int main() {
   test_limits();
   test_decode_before_capped_prefill();
   test_fifo_admission();
   test_failed_decode_and_misuse();
   test_next_turn_reuses_reply();
   for (const bool join : {true, false}) {
      test_concurrent_start_shares_prefix(join);
      for (const uint32_t n_hold : {0u, 1u, 3u, 8u, 64u}) {
         coverage cov;
         for (uint32_t seed = 0; seed < 200; seed++) {
            fuzz(seed, n_hold, join, cov);
         }
         const auto &c = cov.cache;
         std::printf("join=%d hold=%u mem_wait=%u early=%u capped=%u full=%u "
                     "hit=%llu skip=%llu dedup=%llu evict=%llu\n",
                     join, n_hold, cov.n_mem_wait, cov.n_early, cov.n_capped, cov.n_full,
                     static_cast<unsigned long long>(c.n_hit),
                     static_cast<unsigned long long>(c.n_skip),
                     static_cast<unsigned long long>(c.n_dedup),
                     static_cast<unsigned long long>(c.n_evict));
         CHECK(cov.n_mem_wait > 0 && cov.n_early > 0 && cov.n_capped > 0 && cov.n_full > 0);
         CHECK((c.n_hit > 0) == (n_hold > 0) && (c.n_evict > 0) == (n_hold > 0));
         CHECK(join || c.n_skip == 0);
         CHECK(n_hold < 3 || ((c.n_skip > 0) == join && c.n_dedup > 0));
      }
   }
   return 0;
}
