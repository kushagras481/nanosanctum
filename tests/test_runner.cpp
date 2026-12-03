#include "check.h"
#include "fake_gen.h"
#include "runner.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <optional>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using ns::job_st;

ns::update read(ns::job &j) {
   const auto end = std::chrono::steady_clock::now() + LONG;
   auto u = j.next(LONG);
   CHECK(std::chrono::steady_clock::now() < end);
   CHECK(!u.toks.empty() || u.st != job_st::live);
   return u;
}

ns::update drain(ns::job &j) {
   ns::update all;
   while (all.st == job_st::live) {
      const auto u = read(j);
      all.toks.insert(all.toks.end(), u.toks.begin(), u.toks.end());
      all.n_cached = u.n_cached;
      all.eog = u.eog;
      all.st = u.st;
   }
   return all;
}

void wait_jobs(const ns::runner &r, size_t n) {
   const auto end = std::chrono::steady_clock::now() + LONG;
   while (r.n_jobs() != n) {
      CHECK(std::chrono::steady_clock::now() < end);
      std::this_thread::yield();
   }
}

void test_results() {
   fake_gen g;
   ns::runner r{g, 8};
   CHECK(r.state() == job_st::live);
   std::vector<std::thread> clients;
   for (int c = 0; c < 4; c++) {
      clients.emplace_back([&, c] {
         for (int i = 0; i < 50; i++) {
            const ns::token base = 1000 * (c + 1) + 10 * i;
            const auto a = r.submit({base}, 7, true);
            const auto out = drain(*a);
            CHECK(out.st == job_st::done && !out.eog && out.toks.size() == 7);
            CHECK(out.n_cached == static_cast<size_t>(base));
            for (int k = 0; k < 7; k++) {
               CHECK(out.toks[k] == base + k);
            }
            const auto again = a->next(0ms);
            CHECK(again.st == job_st::done && again.toks.empty());
         }
      });
   }
   for (auto &t : clients) {
      t.join();
   }
   const auto stop = r.submit({5}, 7, false);
   const auto out = drain(*stop);
   CHECK(out.st == job_st::done && out.eog && out.toks.size() == 5);
   CHECK(drain(*r.submit({}, 7, false)).st == job_st::rejected);
   CHECK(g.n_threads() == 1 && !g.used_by(std::this_thread::get_id()));
   CHECK(g.n_cancel() == 0);
}

void test_cancel() {
   fake_gen g{true};
   ns::runner r{g, 8};
   auto a = r.submit({100}, 6, true);
   g.wait_in_step();
   auto b = r.submit({200}, 6, true);
   auto c = r.submit({300}, 6, true);
   CHECK(a->next(0ms).st == job_st::live);
   b.reset();
   CHECK(g.n_submit() == 1);
   g.free_steps(1);
   g.wait_in_step();
   CHECK(g.n_submit() == 2 && g.n_cancel() == 0 && r.n_jobs() == 2);
   CHECK(read(*a).toks == toks{100});

   a.reset();
   CHECK(g.n_cancel() == 0 && r.n_jobs() == 2);
   g.free_steps(1);
   g.wait_cancels(1);
   g.open();
   const auto out = drain(*c);
   CHECK(out.st == job_st::done && out.toks.size() == 6 && out.toks[0] == 300);
   c.reset();
   wait_jobs(r, 0);
   CHECK(g.n_cancel() == 1 && g.n_bad_cancel() == 0);
}

void test_stats() {
   {
      fake_gen g;
      ns::runner r{g, 8};
      const auto s = r.stats(LONG);
      CHECK(s && s->n_cells == 100 && s->n_active == 0 && s->cache.n_hit == 0);
      CHECK(drain(*r.submit({100}, 3, true)).st == job_st::done);
      const auto t = r.stats(LONG);
      CHECK(t && t->n_active == 0 && t->cache.n_hit == 1);
      CHECK(g.n_threads() == 1 && !g.used_by(std::this_thread::get_id()));
      r.stop();
      const auto beg = std::chrono::steady_clock::now();
      CHECK(!r.stats(LONG));
      CHECK(std::chrono::steady_clock::now() - beg < LONG / 2);
   }
   fake_gen g{true};
   ns::runner r{g, 8};
   const auto a = r.submit({100}, 6, true);
   g.wait_in_step();
   const auto beg = std::chrono::steady_clock::now();
   CHECK(!r.stats(100ms));
   CHECK(std::chrono::steady_clock::now() - beg >= 100ms);
   std::atomic<bool> got = false;
   std::optional<ns::gen_stats> s;
   std::thread t{[&] {
      s = r.stats(LONG);
      got = true;
   }};
   std::this_thread::sleep_for(50ms);
   CHECK(!got);
   g.free_steps(1);
   t.join();
   CHECK(s && s->n_active == 1 && s->cache.n_hit == 1);
   g.open();
   CHECK(drain(*a).toks.size() == 6);
   CHECK(g.n_threads() == 1);
}

void test_stats_load() {
   fake_gen g;
   ns::runner r{g, 8};
   std::atomic<bool> stop = false;
   std::atomic<int> n_snap = 0;
   std::vector<std::thread> polls;
   for (int p = 0; p < 2; p++) {
      polls.emplace_back([&] {
         while (!stop) {
            const auto s = r.stats(LONG);
            CHECK(s && s->n_cells == 100 && s->n_active <= 4);
            n_snap++;
         }
      });
   }
   std::vector<std::thread> clients;
   for (int c = 0; c < 4; c++) {
      clients.emplace_back([&, c] {
         for (int i = 0; i < 100; i++) {
            CHECK(drain(*r.submit({1000 * (c + 1) + i}, 5, true)).toks.size() == 5);
         }
      });
   }
   for (auto &t : clients) {
      t.join();
   }
   stop = true;
   for (auto &t : polls) {
      t.join();
   }
   CHECK(n_snap > 0);
   const auto s = r.stats(LONG);
   CHECK(s && s->n_active == 0 && s->cache.n_hit == 400);
   CHECK(g.n_threads() == 1);
}

void test_slow_reader() {
   fake_gen g;
   ns::runner r{g, 8};
   const auto slow = r.submit({100}, 50, true);
   for (int i = 0; i < 5; i++) {
      CHECK(drain(*r.submit({500}, 60, true)).toks.size() == 60);
   }
   const auto u = slow->next(0ms);
   CHECK(u.toks.size() == 50 && u.st == job_st::done);
}

void test_busy() {
   fake_gen g{true};
   ns::runner r{g, 2};
   auto a = r.submit({100}, 2, true);
   auto b = r.submit({200}, 2, true);
   CHECK(r.submit({300}, 2, true)->next(0ms).st == job_st::busy);
   CHECK(r.n_jobs() == 2);
   g.open();
   CHECK(drain(*a).st == job_st::done);
   CHECK(r.submit({300}, 2, true)->next(0ms).st == job_st::busy);
   a.reset();
   wait_jobs(r, 1);
   const auto c = r.submit({300}, 2, true);
   CHECK(drain(*c).toks == (toks{300, 301}));
   CHECK(drain(*b).st == job_st::done);
}

void test_stop() {
   {
      fake_gen g;
      ns::runner r{g, 2};
   }
   fake_gen g{true};
   std::atomic<int> n_fail = 0;
   ns::runner r{g, 4, [&] { n_fail++; }};
   const auto a = r.submit({100}, 9, true);
   g.wait_in_step();
   const auto b = r.submit({200}, 9, true);
   std::thread t{[&] { r.stop(); }};
   while (r.state() == job_st::live) {
      std::this_thread::yield();
   }
   CHECK(r.submit({300}, 9, true)->next(0ms).st == job_st::stopped);
   g.free_steps(1);
   t.join();
   const auto out = drain(*a);
   CHECK(out.st == job_st::stopped && out.toks == toks{100});
   CHECK(drain(*b).st == job_st::stopped && g.n_submit() == 1);
   r.stop();
   CHECK(r.state() == job_st::stopped && r.error().empty() && n_fail == 0);
}

void test_failure() {
   struct {
      fault f;
      size_t n_toks;
      int n_submit;
      job_st empty;
      const char *err;
   } const cases[] = {
      {fault::submit, 1, 2, job_st::rejected, "submit broke"},
      {fault::step, 0, 2, job_st::failed, "step broke"},
      {fault::stray, 0, 2, job_st::failed, "event for an unknown request"},
      {fault::cancel, 1, 4, job_st::rejected, "cancel broke"},
      {fault::lost, 1, 4, job_st::rejected, "cancel of an unknown request"},
   };
   for (const auto &t : cases) {
      fake_gen g{true};
      std::atomic<int> n_fail = 0;
      ns::runner r{g, 8, [&] { n_fail++; }};
      const auto a = r.submit({100}, 9, true);
      g.wait_in_step();
      auto cut = r.submit({150}, 9, true);
      g.free_steps(1);
      g.wait_in_step();
      CHECK(read(*a).toks == toks{100} && g.n_submit() == 2);
      const auto empty = r.submit({}, 9, true);
      const auto b = r.submit({200}, 9, true);
      const auto c = r.submit({300}, 9, true);
      cut.reset();
      g.set_fault(t.f);
      g.free_steps(1);
      const auto out = drain(*a);
      CHECK(out.st == job_st::failed && out.toks.size() == t.n_toks);
      CHECK(drain(*b).st == job_st::failed && drain(*c).st == job_st::failed);
      CHECK(drain(*empty).st == t.empty);
      CHECK(r.state() == job_st::failed && r.error() == t.err);
      CHECK(r.submit({400}, 9, true)->next(0ms).st == job_st::failed);
      r.stop();
      CHECK(n_fail == 1 && r.state() == job_st::failed && g.n_submit() == t.n_submit);
      CHECK(r.n_jobs() == 4);
   }
}

void test_stress() {
   fake_gen g;
   ns::runner r{g, 6};
   std::atomic<int> n_done = 0;
   std::atomic<int> n_cut = 0;
   std::atomic<int> n_busy = 0;
   std::vector<std::thread> clients;
   for (uint32_t c = 0; c < 8; c++) {
      clients.emplace_back([&, c] {
         std::mt19937 rng{c};
         for (int i = 0; i < 400; i++) {
            const auto base = static_cast<ns::token>(1000 * c + i);
            const uint32_t n_gen = 1 + rng() % 30;
            const uint32_t n_read = rng() % 40;
            const auto j = r.submit({base}, n_gen, true);
            uint32_t n = 0;
            auto st = job_st::live;
            while (st == job_st::live && n < n_read) {
               const auto u = read(*j);
               for (const auto t : u.toks) {
                  CHECK(t == base + static_cast<ns::token>(n));
                  n++;
               }
               st = u.st;
            }
            CHECK(st == job_st::live || st == job_st::done || st == job_st::busy);
            CHECK(st != job_st::done || n == n_gen);
            n_done += st == job_st::done;
            n_cut += st == job_st::live;
            n_busy += st == job_st::busy;
         }
      });
   }
   for (auto &t : clients) {
      t.join();
   }
   wait_jobs(r, 0);
   CHECK(r.state() == job_st::live && g.idle() && g.n_bad_cancel() == 0);
   CHECK(n_done > 0 && n_cut > 0 && g.n_cancel() > 0);
   std::printf("stress: done=%d cut=%d busy=%d cancelled=%d\n", n_done.load(), n_cut.load(),
               n_busy.load(), g.n_cancel());
}

void test_reuse() {
   fake_gen g;
   ns::runner r{g, 1};
   for (int i = 0; i < 20000; i++) {
      const auto j = r.submit(i % 2 ? toks{1} : toks{}, 1, true);
      CHECK(read(*j).st == (i % 2 ? job_st::done : job_st::rejected));
   }
}

}

int main() {
   test_results();
   test_cancel();
   test_stats();
   test_stats_load();
   test_slow_reader();
   test_busy();
   test_reuse();
   test_stop();
   test_failure();
   test_stress();
   return 0;
}
