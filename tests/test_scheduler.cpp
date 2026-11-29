#include "check.h"
#include "scheduler.h"

#include <map>
#include <random>
#include <set>
#include <vector>

namespace {

using toks = std::vector<ns::token>;

void finish_all(ns::scheduler &s) {
   while (!s.idle()) {
      const auto items = s.plan();
      CHECK(!items.empty());
      s.commit(items);
      for (const auto &it : items) {
         if (it.out) {
            (void)s.accept(it.seq, 7, false);
         }
      }
   }
   CHECK(s.ledger().used() == 0 && s.ledger().committed() == 0);
}

void test_limits() {
   CHECK(throws([] { ns::scheduler s({16, 4, 3, 1}); }));
   CHECK(throws([] { ns::scheduler s({16, 4, 8, 0}); }));

   ns::scheduler s({16, 2, 8, 4});
   CHECK(!s.submit({}, 1));
   CHECK(!s.submit(toks(4, 1), 0));
   CHECK(!s.submit(toks(10, 1), 8));
   CHECK(!s.submit(toks(1, 1), UINT32_MAX));
   CHECK(s.idle());
   CHECK(s.submit(toks(10, 1), 7));
   (void)s.plan();
   CHECK(s.ledger().avail() == 0);
   finish_all(s);
}

void test_decode_before_capped_prefill() {
   ns::scheduler s({64, 2, 8, 3});
   CHECK(s.submit(toks(2, 1), 8));
   s.commit(s.plan());
   CHECK(!s.accept(0, 9, false));

   CHECK(s.submit(toks(10, 2), 1));
   const auto items = s.plan();
   CHECK(items.size() == 4);
   CHECK(items[0].seq == 0 && items[0].tok == 9 && items[0].pos == 2 && items[0].out);
   for (size_t i = 1; i < items.size(); i++) {
      CHECK(items[i].seq == 1 && items[i].pos == static_cast<int32_t>(i - 1) && !items[i].out);
   }
   s.commit(items);
   CHECK(s.accept(0, 9, true));

   CHECK(s.plan().size() == 7);
   finish_all(s);
}

void test_fifo_admission() {
   ns::scheduler s({20, 3, 8, 8});
   const auto a = s.submit(toks(10, 1), 1);
   const auto b = s.submit(toks(15, 1), 1);
   const auto c = s.submit(toks(2, 1), 1);
   CHECK(a && b && c);
   (void)s.plan();
   CHECK(s.n_active() == 1 && s.n_waiting() == 2);
   CHECK(s.req_at(0) == *a);
   finish_all(s);
}

void test_failed_decode_and_misuse() {
   ns::scheduler s({32, 2, 8, 4});
   CHECK(s.submit(toks(4, 1), 2));
   const auto items = s.plan();
   CHECK(s.ledger().used() == 0);
   CHECK(s.plan().size() == items.size());
   CHECK(throws([&] { (void)s.accept(0, 1, false); }));
   CHECK(throws([&] { (void)s.accept(1, 1, false); }));
   s.commit(items);
   CHECK(throws([&] { s.commit(items); }));
   CHECK(s.ledger().used() == 4);
   CHECK(s.plan().empty());
   CHECK(!s.accept(0, 1, false));
   finish_all(s);
}

struct track {
   toks want;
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
};

void fuzz(uint32_t seed, coverage &cov) {
   std::mt19937 rng{seed};
   const uint32_t n_batch = 4 + rng() % 13;
   const uint32_t n_prefill = 1 + rng() % 8;
   const ns::sched_cfg cfg{96, 4, n_batch, n_prefill};
   ns::scheduler s{cfg};
   std::map<ns::req_id, track> reqs;
   uint32_t n_left = 60;
   uint32_t n_steps = 0;
   ns::req_id n_started = 0;

   while (n_left > 0 || !s.idle()) {
      CHECK(++n_steps < 20000);
      if (n_left > 0 && rng() % 3 == 0) {
         toks p(1 + rng() % 50);
         for (auto &t : p) {
            t = static_cast<ns::token>(rng() % 1000);
         }
         const uint32_t n_gen = 1 + rng() % 40;
         const uint32_t stop = rng() % 60;
         const auto id = s.submit(p, n_gen);
         CHECK(id);
         reqs.emplace(*id, track{p, n_gen, stop});
         n_left--;
      }

      const auto items = s.plan();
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
         if (t.n_seen == 0) {
            CHECK(id == n_started);
            n_started++;
         }
         CHECK(static_cast<size_t>(it.pos) == t.n_seen && it.tok == t.want[t.n_seen]);
         t.n_seen++;
         CHECK(it.out == (t.n_seen == t.want.size()));
      }
      CHECK(dec.empty());
      CHECK(n_dec == 0 || n_pre <= cfg.n_prefill);
      cov.n_capped += n_dec > 0 && n_pre == cfg.n_prefill && items.size() < cfg.n_batch;

      s.commit(items);
      for (const auto &it : items) {
         if (!it.out) {
            continue;
         }
         auto &t = reqs.at(s.req_at(it.seq));
         const bool eog = t.n_out == t.stop;
         const auto tok = static_cast<ns::token>(rng() % 1000);
         t.n_out++;
         t.want.push_back(tok);
         t.done = eog || t.n_out == t.n_gen;
         cov.n_early += eog && t.n_out < t.n_gen;
         CHECK(s.accept(it.seq, tok, eog) == t.done);
      }
   }

   for (const auto &[id, t] : reqs) {
      CHECK(t.done);
   }
   CHECK(s.ledger().used() == 0 && s.ledger().committed() == 0);
}

}

int main() {
   test_limits();
   test_decode_before_capped_prefill();
   test_fifo_admission();
   test_failed_decode_and_misuse();

   coverage cov;
   for (uint32_t seed = 0; seed < 200; seed++) {
      fuzz(seed, cov);
   }
   std::printf("mem_wait=%u early=%u capped=%u full=%u\n", cov.n_mem_wait, cov.n_early,
               cov.n_capped, cov.n_full);
   CHECK(cov.n_mem_wait > 0 && cov.n_early > 0 && cov.n_capped > 0 && cov.n_full > 0);
   return 0;
}
