#include "check.h"
#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr int SKIP = 77;
constexpr uint32_t N_GEN = 6;
constexpr ns::engine_cfg CFG{512, 4, 64, 16};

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

}

int main(int argc, char **argv) {
   if (argc != 2 || !std::filesystem::exists(argv[1])) {
      std::fprintf(stderr, "model not found\n");
      return SKIP;
   }
   const ns::backend be;
   const auto model = ns::load_model(argv[1]);
   CHECK(model);
   const llama_vocab *vocab = llama_model_get_vocab(model.get());
   ns::engine e{model.get(), CFG};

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

   const auto full = e.submit(std::vector<ns::token>(e.sched().ledger().cap(), 100), 1);
   CHECK(full);
   while (!e.idle()) {
      (void)e.step();
   }
   return 0;
}
