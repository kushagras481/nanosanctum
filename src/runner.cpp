#include "runner.h"

#include <exception>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace ns {

struct job_state {
   std::mutex m;
   std::condition_variable cv;
   update out;
   std::atomic<bool> cut = false;
   std::shared_ptr<std::atomic<size_t>> cnt;

   ~job_state() { release(); }

   void release() {
      if (cnt) {
         --*cnt;
         cnt.reset();
      }
   }

   void add(const event &ev) {
      {
         const std::lock_guard lk{m};
         out.toks.push_back(ev.tok);
         out.n_cached = ev.n_cached;
         out.eog = ev.eog;
         if (ev.done) {
            out.st = job_st::done;
         }
      }
      cv.notify_all();
   }

   void end(job_st st) {
      {
         const std::lock_guard lk{m};
         if (out.st == job_st::live) {
            out.st = st;
         }
      }
      cv.notify_all();
   }
};

job::~job() {
   s_->cut = true;
   const std::lock_guard lk{s_->m};
   if (s_->out.st != job_st::live) {
      s_->release();
   }
}

update job::next(std::chrono::milliseconds wait) {
   std::unique_lock lk{s_->m};
   auto &out = s_->out;
   s_->cv.wait_for(lk, wait, [&] { return !out.toks.empty() || out.st != job_st::live; });
   return {std::exchange(out.toks, {}), out.n_cached, out.eog, out.st};
}

runner::runner(gen &g, size_t max_jobs, std::function<void()> on_fail)
    : gen_{g}, max_jobs_{max_jobs}, on_fail_{std::move(on_fail)}, thr_{[this] { loop(); }} {}

runner::~runner() { stop(); }

std::unique_ptr<job> runner::submit(std::vector<token> toks, uint32_t n_gen, bool ignore_eog) {
   auto s = std::make_shared<job_state>();
   auto out = std::make_unique<job>(s);
   {
      const std::lock_guard lk{m_};
      if (st_ != job_st::live) {
         s->out.st = st_;
         return out;
      }
      if (*n_jobs_ >= max_jobs_) {
         s->out.st = job_st::busy;
         return out;
      }
      ++*n_jobs_;
      s->cnt = n_jobs_;
      inbox_.push_back({std::move(toks), n_gen, ignore_eog, std::move(s)});
   }
   cv_.notify_one();
   return out;
}

void runner::stop() {
   {
      const std::lock_guard lk{m_};
      if (st_ == job_st::live) {
         st_ = job_st::stopped;
      }
   }
   cv_.notify_one();
   if (thr_.joinable()) {
      thr_.join();
   }
}

std::optional<gen_stats> runner::stats(std::chrono::milliseconds wait) {
   std::unique_lock lk{m_};
   const uint64_t n = n_snap_;
   want_ = true;
   cv_.notify_one();
   snap_cv_.wait_for(lk, wait, [&] { return n_snap_ != n || st_ != job_st::live; });
   if (n_snap_ == n) {
      return std::nullopt;
   }
   return snap_;
}

job_st runner::state() const {
   const std::lock_guard lk{m_};
   return st_;
}

std::string runner::error() const {
   const std::lock_guard lk{m_};
   return err_;
}

void runner::loop() {
   auto st = job_st::stopped;
   try {
      run();
   }
   catch (const std::exception &e) {
      const std::lock_guard lk{m_};
      st = st_ = job_st::failed;
      err_ = e.what();
   }
   {
      const std::lock_guard lk{m_};
      in_.insert(in_.end(), std::make_move_iterator(inbox_.begin()),
                 std::make_move_iterator(inbox_.end()));
      inbox_.clear();
   }
   snap_cv_.notify_all();
   for (const auto &r : in_) {
      r.st->end(st);
   }
   for (const auto &[id, s] : live_) {
      s->end(st);
   }
   in_.clear();
   live_.clear();
   if (st == job_st::failed && on_fail_) {
      on_fail_();
   }
}

void runner::run() {
   while (true) {
      {
         std::unique_lock lk{m_};
         cv_.wait(lk, [&] {
            return st_ != job_st::live || want_ || !inbox_.empty() || !gen_.idle();
         });
         if (st_ != job_st::live) {
            return;
         }
         in_.swap(inbox_);
      }
      for (auto &r : in_) {
         if (r.st->cut) {
            continue;
         }
         if (const auto id = gen_.submit(std::move(r.toks), r.n_gen, r.ignore_eog)) {
            live_.emplace(*id, r.st);
         }
         else {
            r.st->end(job_st::rejected);
         }
      }
      in_.clear();
      std::erase_if(live_, [&](const auto &e) {
         if (!e.second->cut) {
            return false;
         }
         if (!gen_.cancel(e.first)) {
            throw std::logic_error("cancel of an unknown request");
         }
         return true;
      });
      if (!gen_.idle()) {
         for (const auto &ev : gen_.step()) {
            const auto it = live_.find(ev.req);
            if (it == live_.end()) {
               throw std::logic_error("event for an unknown request");
            }
            it->second->add(ev);
            if (ev.done) {
               live_.erase(it);
            }
         }
      }
      if (want_.exchange(false)) {
         auto s = gen_.stats();
         {
            const std::lock_guard lk{m_};
            snap_ = s;
            n_snap_++;
         }
         snap_cv_.notify_all();
      }
   }
}

}
