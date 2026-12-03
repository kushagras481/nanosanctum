#pragma once

#include "gen.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <string>
#include <vector>

namespace ns {

class usage {
public:
   explicit usage(const scheduler &s) : sched_{s}, base_{s.cache().stats()} {}

   void add(req_id req) { wait_.push_back({req, false}); }
   void cancel(req_id req);
   std::vector<req_id> step();
   std::string report() const;

private:
   struct entry {
      req_id req;
      bool held;
   };

   const scheduler &sched_;
   cache_stats base_;
   std::deque<entry> wait_;
   uint32_t used_ = 0;
   uint32_t committed_ = 0;
   uint64_t unused_ = 0;
   uint64_t idle_ = 0;
   uint32_t max_idle_ = 0;
   uint64_t n_steps_ = 0;
   uint64_t n_held_ = 0;
   uint64_t n_held_steps_ = 0;
   size_t max_held_ = 0;
};

class meter : public gen {
public:
   meter(gen &g, const scheduler &s) : gen_{g}, use_{s} {}

   [[nodiscard]] std::optional<req_id> submit(std::vector<token> toks, uint32_t n_gen,
                                              bool ignore_eog) override;
   std::vector<event> step() override;
   bool cancel(req_id req) override;
   bool idle() const override { return gen_.idle(); }
   gen_stats stats() const override { return gen_.stats(); }

   const usage &use() const { return use_; }

private:
   gen &gen_;
   usage use_;
};

}
