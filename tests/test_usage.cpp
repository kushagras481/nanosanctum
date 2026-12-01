#include "check.h"
#include "fake_mem.h"
#include "usage.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using toks = std::vector<ns::token>;
using reqs = std::vector<ns::req_id>;

class sched_gen : public ns::gen {
public:
   explicit sched_gen(const ns::sched_cfg &cfg) : mem_{cfg.n_cells}, sched_{cfg, mem_} {}

   std::optional<ns::req_id> submit(toks t, uint32_t n_gen, bool) override {
      return sched_.submit(std::move(t), n_gen);
   }

   std::vector<ns::event> step() override {
      n_step_++;
      const auto items = sched_.plan();
      for (const auto &it : items) {
         mem_.decode(it.seq, static_cast<uint32_t>(it.pos), it.tok);
      }
      sched_.commit(items);
      std::vector<ns::event> evs;
      for (const auto &it : items) {
         if (it.out) {
            const auto req = sched_.req_at(it.seq);
            evs.push_back({req, 7, 0, false, sched_.accept(it.seq, 7, false)});
         }
      }
      return evs;
   }

   bool cancel(ns::req_id req) override { return sched_.cancel(req); }
   bool idle() const override { return sched_.idle(); }

   const ns::scheduler &sched() const { return sched_; }
   int n_step() const { return n_step_; }

private:
   fake_mem mem_;
   ns::scheduler sched_;
   int n_step_ = 0;
};

bool has(const ns::usage &u, const std::string &line) {
   return ("\n" + u.report()).find("\n# " + line + "\n") != std::string::npos;
}

void finish_all(ns::gen &g) {
   while (!g.idle()) {
      (void)g.step();
   }
}

void test_held() {
   sched_gen g{{64, 1, 8, 8, 0}};
   ns::usage u{g.sched()};
   const auto add = [&] {
      const auto req = g.submit(toks(4, 1), 2, true);
      CHECK(req);
      u.add(*req);
      return *req;
   };
   const auto step = [&] {
      (void)g.step();
      return u.step();
   };

   add();
   const auto b = add();
   const auto c = add();
   CHECK(step().empty());
   CHECK(has(u, "held=2") && has(u, "peak_held=2") && has(u, "held_steps=1"));
   CHECK(step().empty());
   CHECK(step() == reqs{b});
   CHECK(step().empty());
   CHECK(step() == reqs{c});
   CHECK(step().empty());
   CHECK(g.idle());
   CHECK(has(u, "held=2") && has(u, "peak_held=2") && has(u, "held_steps=4"));

   add();
   CHECK(step().empty());
   CHECK(has(u, "held=2") && has(u, "held_steps=4") && has(u, "steps=7"));
}

void test_report() {
   sched_gen g{{24, 2, 4, 4, 4}};
   CHECK(has(ns::usage{g.sched()}, "cap=24") && has(ns::usage{g.sched()}, "mean_idle=0.0"));
   const toks t{1, 2, 3, 4, 5, 6};
   for (int i = 0; i < 2; i++) {
      CHECK(g.submit(t, 1, true));
      finish_all(g);
   }
   CHECK(g.sched().cache().stats().n_hit == 5);

   ns::meter m{g, g.sched()};
   toks u = t;
   u.insert(u.end(), {10, 11, 12, 13});
   CHECK(m.submit(u, 2, true) && m.submit(u, 2, true));
   const auto big = m.submit(toks(12, 50), 4, true);
   CHECK(big);
   for (int i = 0; i < 3; i++) {
      (void)m.step();
      CHECK(g.sched().n_waiting() == 1);
   }
   (void)m.step();
   CHECK(g.sched().n_waiting() == 0);
   CHECK(m.submit(toks(12, 60), 2, true));
   (void)m.step();
   CHECK(g.sched().n_waiting() == 1);
   CHECK(m.cancel(*big));
   for (int i = 0; i < 3; i++) {
      (void)m.step();
   }
   CHECK(m.use().report() == "# cap=24\n# peak_used=20\n# peak_committed=24\n"
                             "# mean_unused=5.0\n# mean_idle=6.5\n# peak_idle=10\n"
                             "# held=2\n# peak_held=1\n# held_steps=4\n# steps=8\n"
                             "# hit=12\n# skip=3\n# dedup=1\n# evict=10\n");
   const ns::usage late{g.sched()};
   CHECK(has(late, "hit=0") && has(late, "skip=0") && has(late, "dedup=0"));
   CHECK(has(late, "evict=0") && has(late, "steps=0"));
   finish_all(m);
}

void test_meter() {
   sched_gen g{{64, 1, 8, 8, 0}};
   ns::meter m{g, g.sched()};
   CHECK(m.idle());
   CHECK(m.step().empty());
   CHECK(g.n_step() == 0 && has(m.use(), "steps=0") && has(m.use(), "mean_unused=0.0"));
   CHECK(!m.submit({}, 1, true));
   CHECK(!m.cancel(9));

   const auto a = m.submit(toks(4, 1), 2, true);
   const auto b = m.submit(toks(4, 1), 2, true);
   const auto c = m.submit(toks(4, 1), 2, true);
   const auto d = m.submit(toks(4, 1), 2, true);
   CHECK(a && b && c && d && !m.idle());
   CHECK(m.cancel(*d));
   CHECK(!m.cancel(*d));
   CHECK(m.step().size() == 1);
   CHECK(has(m.use(), "held=2") && has(m.use(), "peak_held=2"));
   CHECK(m.cancel(*b));
   CHECK(m.cancel(*a));
   CHECK(m.step().size() == 1);
   CHECK(has(m.use(), "held=2") && has(m.use(), "held_steps=1"));
   const auto e = m.submit(toks(4, 1), 1, true);
   CHECK(e);
   (void)m.step();
   CHECK(has(m.use(), "held=3") && has(m.use(), "held_steps=2"));
   finish_all(m);
   CHECK(has(m.use(), "held=3") && has(m.use(), "steps=4") && g.n_step() == 4);
   CHECK(m.step().empty() && g.n_step() == 4);
}

void test_behind_held() {
   sched_gen g{{64, 1, 8, 8, 0}};
   ns::meter m{g, g.sched()};
   CHECK(m.submit(toks(4, 1), 2, true) && m.submit(toks(4, 1), 2, true));
   (void)m.step();
   CHECK(has(m.use(), "held=1"));
   const auto c = m.submit(toks(4, 1), 2, true);
   CHECK(c && m.cancel(*c));
   (void)m.step();
   CHECK(has(m.use(), "held=1") && has(m.use(), "held_steps=2"));
   finish_all(m);

   CHECK(m.submit(toks(4, 1), 2, true) && m.submit(toks(4, 1), 2, true));
   (void)m.step();
   CHECK(has(m.use(), "held=2"));
   CHECK(!m.submit({}, 1, true));
   (void)m.step();
   CHECK(has(m.use(), "held=2") && has(m.use(), "held_steps=4"));
   finish_all(m);
   CHECK(has(m.use(), "peak_used=4") && has(m.use(), "peak_committed=5"));
}

}

int main() {
   test_held();
   test_report();
   test_meter();
   test_behind_held();
   return 0;
}
