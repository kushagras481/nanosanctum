#include "check.h"
#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int SKIP = 77;
constexpr uint32_t N_GEN = 6;
constexpr ns::engine_cfg CFG{512, 4, 64, 16, 0};

struct quiz {
   const char *country;
   const char *capital;
   uint32_t n_pad;
};

constexpr quiz QUIZ[] = {
   {"France", "Paris", 0},   {"Japan", "Tokyo", 20}, {"Italy", "Rome", 3},
   {"Germany", "Berlin", 35}, {"Egypt", "Cairo", 1}, {"Spain", "Madrid", 12},
   {"Russia", "Moscow", 28},  {"Greece", "Athens", 7},
};

struct answer {
   const char *want;
   std::string txt;
   uint32_t n_out = 0;
   bool done = false;
};

struct agent {
   const char *name;
   const char *city;
   std::vector<ns::token> toks;
};

void fill(ns::engine &e) {
   CHECK(e.idle());
   CHECK(e.submit(std::vector<ns::token>(e.sched().ledger().cap(), 100), 1));
   size_t n_done = 0;
   while (!e.idle()) {
      for (const auto &ev : e.step()) {
         n_done += ev.done;
      }
   }
   CHECK(n_done == 1);
}

uint32_t check_stats(const ns::engine &e) {
   const auto s = e.stats();
   const auto &kv = e.sched().ledger();
   const auto &pc = e.sched().cache();
   CHECK(s.n_cells == kv.cap() && s.n_used == kv.used() && s.n_committed == kv.committed());
   CHECK(s.n_idle == pc.n_idle() && s.n_nodes == pc.n_nodes());
   CHECK(s.n_active == e.sched().n_active() && s.n_waiting == e.sched().n_waiting());
   CHECK(s.cache.n_hit == pc.stats().n_hit && s.cache.n_skip == pc.stats().n_skip);
   CHECK(s.cache.n_dedup == pc.stats().n_dedup && s.cache.n_evict == pc.stats().n_evict);
   return s.n_shared;
}

size_t ask(ns::engine &e, const llama_vocab *vocab, std::vector<agent> &agents,
           const std::string &pre, const std::string &post, uint32_t &peak) {
   std::map<ns::req_id, size_t> reqs;
   std::vector<answer> ans;
   for (size_t i = 0; i < agents.size(); i++) {
      auto &a = agents[i];
      std::string txt = pre;
      if (a.toks.empty()) {
         txt += std::string{a.name} + " lives in " + a.city + ".";
      }
      auto toks = ns::tokenize(vocab, txt + " " + a.name + post);
      if (!a.toks.empty() && toks.front() == llama_vocab_bos(vocab)) {
         toks.erase(toks.begin());
      }
      a.toks.insert(a.toks.end(), toks.begin(), toks.end());
      const auto id = e.submit(a.toks, N_GEN);
      CHECK(id);
      reqs.emplace(*id, i);
      ans.push_back({a.city, {}});
   }
   while (!e.idle()) {
      peak = std::max(peak, check_stats(e));
      for (const auto &ev : e.step()) {
         const size_t i = reqs.at(ev.req);
         const auto txt = ns::piece(vocab, ev.tok);
         CHECK(txt);
         ans[i].txt += *txt;
         ans[i].done = ev.done;
         agents[i].toks.push_back(ev.tok);
      }
   }
   size_t n_cached = 0;
   for (size_t i = 0; i < agents.size(); i++) {
      std::printf("%s:%s\n", agents[i].name, ans[i].txt.c_str());
      CHECK(ans[i].done && ans[i].txt.find(ans[i].want) != std::string::npos);
      n_cached += agents[i].toks.size() - 1;
   }
   return n_cached;
}

void run_turns(llama_model *model, uint32_t n_hold) {
   const llama_vocab *vocab = llama_model_get_vocab(model);
   ns::engine e{model, {4096, 4, 256, 64, n_hold}};
   std::vector<agent> agents{{"Alice", "Paris", {}},
                             {"Bob", "Tokyo", {}},
                             {"Carol", "Cairo", {}},
                             {"David", "Berlin", {}}};

   std::string sys;
   for (uint32_t i = 0; i < 80; i++) {
      sys += "The sky is blue. ";
   }
   const size_t n_sys = ns::tokenize(vocab, sys).size() - 1;
   CHECK(n_sys > 256);

   uint32_t peak = 0;
   size_t n_prev = ask(e, vocab, agents, sys, "'s home city is", peak);
   const auto first = e.sched().cache().stats();
   for (uint32_t turn = 0; turn < 2; turn++) {
      const auto before = e.sched().cache().stats();
      const size_t n_cached =
          ask(e, vocab, agents, " That is correct.", " lives in the city of", peak);
      const auto after = e.sched().cache().stats();
      CHECK(after.n_hit - before.n_hit == (n_hold > 0 ? n_prev : 0));
      n_prev = n_cached;
   }

   const auto &st = e.sched().cache().stats();
   std::printf("hold=%u sys=%zu first_skip=%llu first_dedup=%llu hit=%llu used=%u nodes=%zu "
               "peak_shared=%u\n",
               n_hold, n_sys, static_cast<unsigned long long>(first.n_skip),
               static_cast<unsigned long long>(first.n_dedup),
               static_cast<unsigned long long>(st.n_hit), e.sched().ledger().used(),
               e.sched().cache().n_nodes(), peak);
   check_stats(e);
   if (n_hold > 0) {
      CHECK(first.n_skip + first.n_dedup >= 3 * n_sys && first.n_skip > 2 * n_sys);
      CHECK(e.sched().ledger().used() + 3 * n_sys <= n_prev);
      CHECK(peak >= 3 * n_sys);
   }
   else {
      CHECK(first.n_skip + first.n_dedup == 0 && e.sched().ledger().used() == 0);
      CHECK(peak == 0);
   }
   fill(e);
}

void run_pressure(llama_model *model) {
   ns::engine e{model, {256, 4, 64, 16, 6}};
   std::mt19937 rng{1};
   std::vector<std::vector<ns::token>> past{{100}};
   std::map<ns::req_id, size_t> reqs;
   uint32_t n_left = 60;
   const uint32_t cap = e.sched().ledger().cap();
   uint32_t peak = 0;
   uint32_t n_whole = 0;
   while (n_left > 0 || !e.idle()) {
      if (n_left > 0 && e.sched().n_waiting() < 3) {
         const auto &h = past[rng() % past.size()];
         std::vector<ns::token> toks{h.begin(), h.begin() + std::min<size_t>(h.size(), 160)};
         const bool whole = rng() % 8 == 0;
         size_t n_new = whole ? cap - toks.size() : 1 + rng() % 40;
         while (n_new-- > 0) {
            toks.push_back(static_cast<ns::token>(100 + rng() % 3));
         }
         const auto id = e.submit(toks, whole ? 1 : 1 + rng() % 16);
         n_whole += whole;
         CHECK(id);
         reqs.emplace(*id, past.size());
         past.push_back(std::move(toks));
         n_left--;
      }
      for (const auto &ev : e.step()) {
         past[reqs.at(ev.req)].push_back(ev.tok);
      }
      peak = std::max(peak, e.sched().ledger().used());
   }
   const auto &st = e.sched().cache().stats();
   std::printf("pressure: peak=%u/%u whole=%u hit=%llu skip=%llu dedup=%llu evict=%llu\n",
               peak, cap, n_whole,
               static_cast<unsigned long long>(st.n_hit),
               static_cast<unsigned long long>(st.n_skip),
               static_cast<unsigned long long>(st.n_dedup),
               static_cast<unsigned long long>(st.n_evict));
   CHECK(peak == cap && n_whole > 1 && st.n_hit > 0 && st.n_evict > 0);
   fill(e);
}

void run_cancel(llama_model *model) {
   const llama_vocab *vocab = llama_model_get_vocab(model);
   ns::engine e{model, {512, 2, 64, 16, 8}};
   std::string pad;
   for (uint32_t i = 0; i < 30; i++) {
      pad += "The grass is green. ";
   }
   const auto cut = ns::tokenize(vocab, pad);
   const auto gone = e.submit(cut, 100);
   const auto kept = e.submit(ns::tokenize(vocab, "The capital of France is"), N_GEN);
   const auto queued = e.submit(ns::tokenize(vocab, "The capital of Japan is"), N_GEN);
   CHECK(gone && kept && queued);
   std::string txt;
   const auto step = [&] {
      for (const auto &ev : e.step()) {
         CHECK(ev.req == *kept);
         const auto p = ns::piece(vocab, ev.tok);
         CHECK(p);
         txt += *p;
      }
   };
   step();
   CHECK(e.sched().n_active() == 2 && e.sched().n_waiting() == 1);
   CHECK(e.cancel(*gone) && !e.cancel(*gone) && e.cancel(*queued));
   while (!e.idle()) {
      step();
   }
   std::printf("cancel:%s\n", txt.c_str());
   CHECK(txt.find("Paris") != std::string::npos && !e.cancel(*kept));
   CHECK(e.sched().ledger().used() == e.sched().ledger().committed());

   const auto n_hit = e.sched().cache().stats().n_hit;
   CHECK(e.submit(cut, 1));
   while (!e.idle()) {
      e.step();
   }
   CHECK(e.sched().cache().stats().n_hit - n_hit >= 32);
   fill(e);
}

void run_no_eog(llama_model *model) {
   constexpr uint32_t N_OUT = 40;
   const llama_vocab *vocab = llama_model_get_vocab(model);
   ns::engine e{model, {512, 3, 64, 16, 8}};
   const auto toks = ns::tokenize(
      vocab, "<|start_header_id|>user<|end_header_id|>\n\nReply with just the word yes."
             "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
   for (uint32_t round = 0; round < 2; round++) {
      const auto stop = e.submit(toks, N_OUT);
      const auto run = e.submit(toks, N_OUT, true);
      const auto cut = e.submit(toks, N_OUT, true);
      CHECK(stop && run && cut);
      std::map<ns::req_id, std::vector<ns::event>> out;
      bool live = true;
      while (!e.idle()) {
         for (const auto &ev : e.step()) {
            CHECK(ev.eog == llama_vocab_is_eog(vocab, ev.tok));
            CHECK(round == 0 || ev.n_cached == toks.size() - 1);
            out[ev.req].push_back(ev);
         }
         if (live && out[*cut].size() == 1) {
            CHECK(e.cancel(*cut));
            live = false;
         }
      }
      const auto &a = out[*stop];
      const auto &b = out[*run];
      std::printf("no_eog: stopped=%zu kept_going=%zu cached=%zu\n", a.size(), b.size(),
                  b.back().n_cached);
      CHECK(!live && out[*cut].size() == 1);
      CHECK(a.size() < N_OUT && a.back().eog && a.back().done);
      CHECK(b.size() == N_OUT && b.back().done);
      CHECK(std::ranges::none_of(b, &ns::event::eog));
   }
}

void run_quiz(llama_model *model) {
   const llama_vocab *vocab = llama_model_get_vocab(model);
   ns::engine e{model, CFG};

   CHECK(e.step().empty());
   CHECK(!e.submit({-1}, 1));
   CHECK(!e.submit({llama_vocab_n_tokens(vocab)}, 1));
   CHECK(!e.submit(std::vector<ns::token>(e.sched().ledger().cap(), 100), 2));

   std::map<ns::req_id, answer> ans;
   size_t n_max = 0;
   for (const auto &q : QUIZ) {
      std::string p;
      for (uint32_t i = 0; i < q.n_pad; i++) {
         p += "The sky is blue. ";
      }
      p += std::string{"The capital of "} + q.country + " is";
      const auto toks = ns::tokenize(vocab, p);
      n_max = std::max(n_max, toks.size());
      const auto id = e.submit(toks, N_GEN);
      CHECK(id);
      ans.emplace(*id, answer{q.capital, {}});
   }
   CHECK(n_max > CFG.n_batch);

   size_t n_peak = 0;
   uint32_t n_steps = 0;
   uint32_t n_mixed = 0;
   uint32_t used = 0;
   while (!e.idle()) {
      CHECK(++n_steps < 1000);
      const auto evs = e.step();
      n_peak = std::max(n_peak, e.sched().n_active());
      used = std::max(used, e.sched().ledger().used());
      n_mixed += evs.size() > 1;
      for (const auto &ev : evs) {
         auto &a = ans.at(ev.req);
         CHECK(!a.done);
         const auto txt = ns::piece(vocab, ev.tok);
         CHECK(txt);
         a.txt += *txt;
         a.n_out++;
         a.done = ev.done;
         CHECK(ev.done == (ev.eog || a.n_out == N_GEN));
      }
   }

   for (const auto &[id, a] : ans) {
      std::printf("%llu: %s\n", static_cast<unsigned long long>(id), a.txt.c_str());
      CHECK(a.done);
      CHECK(a.txt.find(a.want) != std::string::npos);
   }
   std::printf("steps=%u peak_active=%zu multi_output_steps=%u peak_used=%u longest=%zu\n", n_steps,
               n_peak, n_mixed, used, n_max);
   CHECK(n_peak > 1 && n_mixed > 0);
   CHECK(e.sched().ledger().committed() == 0);
   fill(e);
}

}

int main(int argc, char **argv) {
   if (argc != 2 || !std::filesystem::exists(argv[1])) {
      std::fprintf(stderr, "model not found\n");
      return SKIP;
   }
   const ns::backend be;
   const auto model = ns::load_model(argv[1]);
   CHECK(model);
   run_quiz(model.get());
   run_turns(model.get(), 0);
   run_turns(model.get(), 32);
   run_pressure(model.get());
   run_cancel(model.get());
   run_no_eog(model.get());
   return 0;
}
