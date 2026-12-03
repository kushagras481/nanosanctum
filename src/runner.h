#pragma once

#include "gen.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ns {

enum class job_st { live, done, rejected, busy, stopped, failed };

struct update {
   std::vector<token> toks;
   size_t n_cached = 0;
   bool eog = false;
   job_st st = job_st::live;
};

struct job_state;

class job {
public:
   explicit job(std::shared_ptr<job_state> s) : s_{std::move(s)} {}
   ~job();
   job(const job &) = delete;
   job &operator=(const job &) = delete;

   update next(std::chrono::milliseconds wait);

private:
   std::shared_ptr<job_state> s_;
};

class runner {
public:
   runner(gen &g, size_t max_jobs, std::function<void()> on_fail = {});
   ~runner();
   runner(const runner &) = delete;
   runner &operator=(const runner &) = delete;

   [[nodiscard]] std::unique_ptr<job> submit(std::vector<token> toks, uint32_t n_gen,
                                             bool ignore_eog);
   std::optional<gen_stats> stats(std::chrono::milliseconds wait);
   void stop();

   job_st state() const;
   std::string error() const;
   size_t n_jobs() const { return *n_jobs_; }
   size_t max_jobs() const { return max_jobs_; }

private:
   struct request {
      std::vector<token> toks;
      uint32_t n_gen;
      bool ignore_eog;
      std::shared_ptr<job_state> st;
   };

   void loop();
   void run();

   gen &gen_;
   size_t max_jobs_;
   std::function<void()> on_fail_;
   std::shared_ptr<std::atomic<size_t>> n_jobs_ = std::make_shared<std::atomic<size_t>>(0);

   mutable std::mutex m_;
   std::condition_variable cv_;
   std::condition_variable snap_cv_;
   std::vector<request> inbox_;
   job_st st_ = job_st::live;
   std::string err_;
   std::atomic<bool> want_ = false;
   uint64_t n_snap_ = 0;
   gen_stats snap_;

   std::vector<request> in_;
   std::unordered_map<req_id, std::shared_ptr<job_state>> live_;
   std::thread thr_;
};

}
