#pragma once

#include "check.h"
#include "gen.h"

#include <chrono>
#include <condition_variable>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

using toks = std::vector<ns::token>;

constexpr std::chrono::seconds LONG{10};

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

   ns::gen_stats stats() const override {
      const std::lock_guard lk{m_};
      on_thread();
      ns::gen_stats s;
      s.n_cells = 100;
      s.n_active = reqs_.size();
      s.cache.n_hit = static_cast<uint64_t>(n_submit_);
      return s;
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
   void on_thread() const { ids_.insert(std::this_thread::get_id()); }

   mutable std::mutex m_;
   std::condition_variable cv_;
   std::map<ns::req_id, req> reqs_;
   mutable std::set<std::thread::id> ids_;
   ns::req_id next_ = 0;
   bool gated_;
   bool in_step_ = false;
   fault fault_ = fault::none;
   int n_free_ = 0;
   int n_submit_ = 0;
   int n_cancel_ = 0;
   int n_bad_cancel_ = 0;
};
