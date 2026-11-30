#include "args.h"
#include "budget.h"
#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t N_WARM = 64;
constexpr uint64_t MB = 1'000'000;

using clk = std::chrono::steady_clock;
using tokens = std::vector<ns::token>;

struct msg {
   std::chrono::milliseconds wait{0};
   uint32_t n_gen = 0;
   tokens toks;
};

struct workload {
   tokens sys;
   std::vector<std::vector<msg>> turns;
};

struct agent {
   tokens toks;
   size_t turn = 0;
   size_t n_prompt = 0;
   clk::time_point sent;
   clk::time_point queued;
   double held_ms = 0;
   std::optional<clk::time_point> first;
};

struct usage {
   uint32_t used = 0;
   uint32_t committed = 0;
   uint64_t unused = 0;
   uint64_t idle = 0;
   uint32_t max_idle = 0;
   uint64_t n_steps = 0;
   uint64_t n_held_steps = 0;
   size_t max_held = 0;

   void add(const ns::scheduler &s) {
      const auto &kv = s.ledger();
      const uint32_t n_idle = s.cache().n_idle();
      used = std::max(used, kv.used());
      committed = std::max(committed, kv.committed());
      unused += kv.committed() - kv.used();
      idle += n_idle;
      max_idle = std::max(max_idle, n_idle);
      max_held = std::max(max_held, s.n_waiting());
      n_held_steps += s.n_waiting() > 0;
      n_steps++;
   }
};

tokens read_toks(std::istream &in) {
   tokens toks;
   ns::token t;
   while (in >> t) {
      toks.push_back(t);
   }
   return toks;
}

std::optional<workload> load(const char *path) {
   std::ifstream in{path};
   workload w;
   std::string line;
   while (std::getline(in, line)) {
      std::istringstream ss{line};
      std::string key;
      ss >> key;
      if (key == "sys") {
         w.sys = read_toks(ss);
      }
      else if (key == "agent") {
         size_t id = 0;
         int64_t wait = 0;
         int64_t n_gen = 0;
         if (!(ss >> id >> wait >> n_gen) || id > w.turns.size() || wait < 0 || n_gen < 1 ||
             n_gen > UINT32_MAX) {
            return std::nullopt;
         }
         if (id == w.turns.size()) {
            w.turns.emplace_back();
         }
         w.turns[id].push_back(
            {std::chrono::milliseconds{wait}, static_cast<uint32_t>(n_gen), read_toks(ss)});
      }
      else {
         return std::nullopt;
      }
   }
   if (w.sys.empty() || w.turns.empty()) {
      return std::nullopt;
   }
   return w;
}

double ms(clk::time_point beg, clk::time_point end) {
   return std::chrono::duration<double, std::milli>(end - beg).count();
}

void print_mem(const char *stage) {
   if (const auto mem = ns::read_mem()) {
      std::fprintf(stderr, "mem %s used=%llu\n", stage,
                   static_cast<unsigned long long>(mem->used()));
   }
}

bool warm_up(ns::engine &e) {
   if (!e.submit(tokens(N_WARM, 100), 2)) {
      return false;
   }
   while (!e.idle()) {
      e.step();
   }
   return true;
}

bool run(ns::engine &e, const workload &w) {
   std::vector<agent> agents(w.turns.size());
   std::unordered_map<ns::req_id, size_t> reqs;
   std::deque<size_t> queue;
   size_t n_tried = 0;
   uint64_t n_held = 0;
   std::multimap<clk::time_point, size_t> sent;
   const auto send = [&](size_t id) {
      auto &a = agents[id];
      const auto &m = w.turns[id][a.turn];
      a.toks.insert(a.toks.end(), m.toks.begin(), m.toks.end());
      a.n_prompt = a.toks.size();
      a.first.reset();
      a.sent = clk::now() + m.wait;
      sent.emplace(a.sent, id);
   };
   const auto deliver = [&] {
      const size_t id = sent.begin()->second;
      sent.erase(sent.begin());
      auto &a = agents[id];
      const auto req = e.submit(a.toks, w.turns[id][a.turn].n_gen);
      if (!req) {
         std::fprintf(stderr, "agent %zu turn %zu does not fit\n", id, a.turn);
         return false;
      }
      reqs.emplace(*req, id);
      a.queued = clk::now();
      a.held_ms = 0;
      queue.push_back(id);
      return true;
   };
   const auto track = [&](clk::time_point step) {
      const size_t n_wait = e.sched().n_waiting();
      while (queue.size() > n_wait) {
         if (n_tried > 0) {
            auto &a = agents[queue.front()];
            a.held_ms = ms(a.queued, step);
            n_tried--;
         }
         queue.pop_front();
      }
      n_held += n_wait - n_tried;
      n_tried = n_wait;
   };

   const auto before = e.sched().cache().stats();
   usage use;
   std::printf("agent,turn,n_prompt,n_gen,ttft_ms,total_ms,held_ms\n");
   const auto beg = clk::now();
   for (size_t id = 0; id < agents.size(); id++) {
      agents[id].toks = w.sys;
      send(id);
   }
   while (!e.idle() || !sent.empty()) {
      if (e.idle()) {
         std::this_thread::sleep_until(sent.begin()->first);
         if (!deliver()) {
            return false;
         }
      }
      const auto step = clk::now();
      const auto evs = e.step();
      const auto now = clk::now();
      use.add(e.sched());
      track(step);
      while (!sent.empty() && sent.begin()->first <= now) {
         if (!deliver()) {
            return false;
         }
      }
      for (const auto &ev : evs) {
         const size_t id = reqs.at(ev.req);
         auto &a = agents[id];
         a.toks.push_back(ev.tok);
         if (!a.first) {
            a.first = now;
         }
         if (!ev.done) {
            continue;
         }
         reqs.erase(ev.req);
         std::printf("%zu,%zu,%zu,%zu,%.3f,%.3f,%.3f\n", id, a.turn, a.n_prompt,
                     a.toks.size() - a.n_prompt, ms(a.sent, *a.first), ms(a.sent, now),
                     a.held_ms);
         if (++a.turn < w.turns[id].size()) {
            send(id);
         }
      }
   }
   const double wall = ms(beg, clk::now());
   const auto &after = e.sched().cache().stats();
   const double n = static_cast<double>(std::max<uint64_t>(use.n_steps, 1));
   std::printf("# wall_ms=%.3f\n# cap=%u\n# peak_used=%u\n# peak_committed=%u\n"
               "# mean_unused=%.1f\n# mean_idle=%.1f\n# peak_idle=%u\n",
               wall, e.sched().ledger().cap(), use.used, use.committed,
               static_cast<double>(use.unused) / n, static_cast<double>(use.idle) / n,
               use.max_idle);
   std::printf("# held=%llu\n# peak_held=%zu\n# held_steps=%llu\n# steps=%llu\n",
               static_cast<unsigned long long>(n_held), use.max_held,
               static_cast<unsigned long long>(use.n_held_steps),
               static_cast<unsigned long long>(use.n_steps));
   std::printf("# hit=%llu\n# skip=%llu\n# dedup=%llu\n# evict=%llu\n",
               static_cast<unsigned long long>(after.n_hit - before.n_hit),
               static_cast<unsigned long long>(after.n_skip - before.n_skip),
               static_cast<unsigned long long>(after.n_dedup - before.n_dedup),
               static_cast<unsigned long long>(after.n_evict - before.n_evict));
   return true;
}

}

int main(int argc, char **argv) try {
   ns::engine_cfg cfg{0, 0, 0, 0, 0, true};
   uint32_t limit = 0;
   uint32_t reserve = 0;
   if (argc > 1 && std::string_view{argv[argc - 1]} == "--no-join") {
      cfg.join = false;
      argc--;
   }
   if ((argc != 7 && argc != 9) || !ns::parse_n(argv[3], cfg.n_ctx) ||
       !ns::parse_n(argv[4], cfg.n_batch) || !ns::parse_n(argv[5], cfg.n_prefill) ||
       !ns::parse_n(argv[6], cfg.n_hold, 0) ||
       (argc == 9 && (!ns::parse_n(argv[7], limit) || !ns::parse_n(argv[8], reserve, 0)))) {
      std::fprintf(stderr,
                   "usage: %s <model.gguf> <workload> <n_ctx> <n_batch> <n_prefill> <n_hold> "
                   "[<limit_mb> <reserve_mb>] [--no-join]\n",
                   argv[0]);
      return 2;
   }
   cfg.mem_limit = limit * MB;
   cfg.mem_reserve = reserve * MB;
   const auto w = load(argv[2]);
   if (!w) {
      std::fprintf(stderr, "bad workload: %s\n", argv[2]);
      return 2;
   }
   cfg.n_slots = static_cast<uint32_t>(w->turns.size());

   print_mem("start");
   const ns::backend be;
   const auto model = ns::load_model(argv[1]);
   if (!model) {
      std::fprintf(stderr, "failed to load %s\n", argv[1]);
      return 1;
   }
   print_mem("model");
   ns::engine e{model.get(), cfg};
   print_mem("ctx");
   if (!warm_up(e)) {
      return 1;
   }
   print_mem("warm");
   const bool ok = run(e, *w);
   print_mem("end");
   return ok ? 0 : 1;
}
catch (const std::exception &e) {
   std::fprintf(stderr, "error: %s\n", e.what());
   return 1;
}
