#include "usage.h"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace ns {

void usage::cancel(req_id req) {
   std::erase_if(wait_, [&](const entry &e) { return e.req == req; });
}

std::vector<req_id> usage::step() {
   const auto &kv = sched_.ledger();
   const size_t n_wait = sched_.n_waiting();
   const uint32_t n_idle = sched_.cache().n_idle();

   std::vector<req_id> freed;
   while (wait_.size() > n_wait) {
      if (wait_.front().held) {
         freed.push_back(wait_.front().req);
      }
      wait_.pop_front();
   }
   for (auto &e : wait_) {
      n_held_ += !e.held;
      e.held = true;
   }

   used_ = std::max(used_, kv.used());
   committed_ = std::max(committed_, kv.committed());
   unused_ += kv.committed() - kv.used();
   idle_ += n_idle;
   max_idle_ = std::max(max_idle_, n_idle);
   max_held_ = std::max(max_held_, n_wait);
   n_held_steps_ += n_wait > 0;
   n_steps_++;
   return freed;
}

std::string usage::report() const {
   const auto &now = sched_.cache().stats();
   const double n = static_cast<double>(std::max<uint64_t>(n_steps_, 1));
   std::string out;
   const auto add = [&](const char *key, uint64_t val) {
      out += "# " + std::string{key} + "=" + std::to_string(val) + "\n";
   };
   const auto add_mean = [&](const char *key, uint64_t sum) {
      char buf[32];
      std::snprintf(buf, sizeof buf, "%.1f", static_cast<double>(sum) / n);
      out += "# " + std::string{key} + "=" + buf + "\n";
   };
   add("cap", sched_.ledger().cap());
   add("peak_used", used_);
   add("peak_committed", committed_);
   add_mean("mean_unused", unused_);
   add_mean("mean_idle", idle_);
   add("peak_idle", max_idle_);
   add("held", n_held_);
   add("peak_held", max_held_);
   add("held_steps", n_held_steps_);
   add("steps", n_steps_);
   add("hit", now.n_hit - base_.n_hit);
   add("skip", now.n_skip - base_.n_skip);
   add("dedup", now.n_dedup - base_.n_dedup);
   add("evict", now.n_evict - base_.n_evict);
   return out;
}

std::optional<req_id> meter::submit(std::vector<token> toks, uint32_t n_gen, bool ignore_eog) {
   const auto req = gen_.submit(std::move(toks), n_gen, ignore_eog);
   if (req) {
      use_.add(*req);
   }
   return req;
}

std::vector<event> meter::step() {
   if (gen_.idle()) {
      return {};
   }
   auto evs = gen_.step();
   use_.step();
   return evs;
}

bool meter::cancel(req_id req) {
   if (!gen_.cancel(req)) {
      return false;
   }
   use_.cancel(req);
   return true;
}

}
