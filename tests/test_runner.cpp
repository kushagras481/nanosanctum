#include "check.h"
#include "runner.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using ns::job_st;
using toks = std::vector<ns::token>;

constexpr auto LONG = 10s;

enum class fault { none, submit, step, stray, cancel, lost };

class fake_gen : public ns::gen {
public:
   explicit fake_gen(bool gated = false) : gated_{gated} {}

   std::optional<ns::req_id> submit(toks t, uint32_t n_gen, bool ignore_eog) override {
      const std::lock_guard lk{m_};
      on_thread();
      if (t.empty()) {
         return std::nullopt;
      }
      if (fault_ == fault::submit) {
         throw std::runtime_error("submit broke");
      }
      n_submit_++;
      reqs_.emplace(next_, req{t[0], n_gen, 0, ignore_eog});
      return next_++;
   }

   std::vector<ns::event> step() override {
      std::unique_lock lk{m_};
      on_thread();
      in_step_ = true;
      cv_.notify_all();
      cv_.wait(lk, [&] { return !gated_ || n_free_ > 0; });
      in_step_ = false;
      n_free_ -= gated_;
      if (fault_ == fault::step) {
         throw std::runtime_error("step broke");
      }
      if (fault_ == fault::stray) {
         return {{next_, 0, 0, false, false}};
      }
      std::vector<ns::event> evs;
      for (auto it = reqs_.begin(); it != reqs_.end();) {
         auto &r = it->second;
         const bool eog = !r.ignore_eog && r.n_out == 4;
         const auto tok = static_cast<ns::token>(r.base + r.n_out++);
         const bool done = eog || r.n_out == r.n_gen;
         evs.push_back({it->first, tok, static_cast<size_t>(r.base), eog, done});
         it = done ? reqs_.erase(it) : std::next(it);
      }
      cv_.notify_all();
      return evs;
   }

   bool cancel(ns::req_id id) override {
      const std::lock_guard lk{m_};
      on_thread();
      if (fault_ == fault::cancel) {
         throw std::runtime_error("cancel broke");
      }
      if (fault_ == fault::lost) {
         return false;
      }
      const bool ok = reqs_.erase(id) == 1;
      n_cancel_ += ok;
      n_bad_cancel_ += !ok;
      cv_.notify_all();
      return ok;
   }

   bool idle() const override {
      const std::lock_guard lk{m_};
      return reqs_.empty();
   }

   void wait_in_step() {
      std::unique_lock lk{m_};
      CHECK(cv_.wait_for(lk, LONG, [&] { return in_step_ && n_free_ == 0; }));
   }

   void free_steps(int n) {
      {
         const std::lock_guard lk{m_};
         n_free_ += n;
      }
      cv_.notify_all();
   }

   void open() {
      {
         const std::lock_guard lk{m_};
         gated_ = false;
      }
      cv_.notify_all();
   }

   void set_fault(fault f) {
      const std::lock_guard lk{m_};
      fault_ = f;
   }

   void wait_cancels(int n) {
      std::unique_lock lk{m_};
      CHECK(cv_.wait_for(lk, LONG, [&] { return n_cancel_ >= n; }));
   }

   int n_submit() const { return get(n_submit_); }
   int n_cancel() const { return get(n_cancel_); }
   int n_bad_cancel() const { return get(n_bad_cancel_); }
   size_t n_threads() const {
      const std::lock_guard lk{m_};
      return ids_.size();
   }
   bool used_by(std::thread::id id) const {
      const std::lock_guard lk{m_};
      return ids_.contains(id);
   }

private:
   struct req {
      ns::token base;
      uint32_t n_gen;
      uint32_t n_out;
      bool ignore_eog;
   };

   int get(const int &n) const {
      const std::lock_guard lk{m_};
      return n;
   }
   void on_thread() { ids_.insert(std::this_thread::get_id()); }

   mutable std::mutex m_;
   std::condition_variable cv_;
   std::map<ns::req_id, req> reqs_;
   std::set<std::thread::id> ids_;
   ns::req_id next_ = 0;
   bool gated_;
   bool in_step_ = false;
   fault fault_ = fault::none;
   int n_free_ = 0;
   int n_submit_ = 0;
   int n_cancel_ = 0;
   int n_bad_cancel_ = 0;
};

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

}

int main() {
   test_results();
   test_cancel();
   test_slow_reader();
   test_busy();
   test_stop();
   test_failure();
   test_stress();
   return 0;
}
