#include "kv_ledger.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

#define CHECK(x)                                                                                   \
   do {                                                                                            \
      if (!(x)) {                                                                                  \
         std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                              \
         std::exit(1);                                                                             \
      }                                                                                            \
   } while (0)

namespace {

template <class F> bool throws(F f) {
   try {
      f();
   }
   catch (const std::logic_error &) {
      return true;
   }
   return false;
}

void test_reservation() {
   ns::kv_ledger l{100};
   CHECK(l.admit(0, 60));
   CHECK(!l.admit(1, 41));
   CHECK(l.committed() == 60 && l.used() == 0);
   CHECK(l.admit(1, 40));
   CHECK(l.avail() == 0);
   l.append(0, 60);
   CHECK(throws([&] { l.append(0, 1); }));
   CHECK(l.used() == 60);
   CHECK(l.release(0) == 60);
   CHECK(l.avail() == 60 && l.used() == 0);
}

void test_shared_prefix_counts_once() {
   ns::kv_ledger l{100};
   CHECK(l.admit(0, 50));
   l.append(0, 40);
   const auto pre = l.seal(0, 40);
   CHECK(l.committed() == 50 && l.used() == 40);
   for (ns::seq_id s = 1; s < 4; s++) {
      CHECK(l.admit(s, 10, pre));
      CHECK(l.seq_len(s) == 40);
   }
   CHECK(l.committed() == 80 && l.used() == 40);
   CHECK(l.reclaimable(pre) == 0);
   CHECK(l.unpin(pre) == 0);
   for (ns::seq_id s = 0; s < 3; s++) {
      CHECK(l.release(s) == 10);
   }
   CHECK(l.release(3) == 50);
   CHECK(l.committed() == 0 && l.used() == 0);
}

void test_nested_segments() {
   ns::kv_ledger l{100};
   CHECK(l.admit(0, 30));
   l.append(0, 20);
   const auto a = l.seal(0, 8);
   const auto b = l.seal(0, 12);
   CHECK(l.seg_end(a) == 8 && l.seg_end(b) == 20);
   CHECK(l.release(0) == 10);
   CHECK(l.reclaimable(a) == 0);
   CHECK(l.reclaimable(b) == 12);
   CHECK(l.unpin(a) == 0);
   CHECK(l.reclaimable(b) == 20);
   CHECK(l.unpin(b) == 20);
   CHECK(l.committed() == 0 && l.used() == 0);
   CHECK(throws([&] { l.unpin(b); }));
}

void test_misuse_keeps_state() {
   ns::kv_ledger l{100};
   CHECK(l.admit(0, 10));
   l.append(0, 4);
   CHECK(throws([&] { (void)l.admit(0, 1); }));
   CHECK(throws([&] { (void)l.admit(1, 0); }));
   CHECK(throws([&] { (void)l.admit(1, 1, 99); }));
   CHECK(throws([&] { l.append(1, 1); }));
   CHECK(throws([&] { l.seal(0, 0); }));
   CHECK(throws([&] { l.seal(0, 5); }));
   CHECK(throws([&] { l.release(1); }));
   CHECK(l.committed() == 10 && l.used() == 4 && l.seq_len(0) == 4);
}

struct model_seq {
   std::vector<size_t> cells;
   uint32_t n_base;
   uint32_t left;
};

struct model_pin {
   std::vector<size_t> cells;
   uint32_t len;
};

struct cell_model {
   std::vector<uint32_t> refs;
   std::map<ns::seq_id, model_seq> seqs;
   std::map<ns::seg_id, model_pin> pins;

   uint32_t used() const {
      return std::count_if(refs.begin(), refs.end(), [](uint32_t n) { return n > 0; });
   }

   uint32_t committed() const {
      uint32_t n = used();
      for (const auto &[id, s] : seqs) {
         n += s.left;
      }
      return n;
   }

   void hold(const std::vector<size_t> &cells) {
      for (const size_t c : cells) {
         refs[c]++;
      }
   }

   void drop(const std::vector<size_t> &cells) {
      for (const size_t c : cells) {
         CHECK(refs[c] > 0);
         refs[c]--;
      }
   }

   size_t take() {
      const auto it = std::find(refs.begin(), refs.end(), 0u);
      CHECK(it != refs.end());
      *it = 1;
      return std::distance(refs.begin(), it);
   }
};

struct coverage {
   uint32_t n_reject = 0;
   uint32_t n_shared = 0;
   uint32_t n_blocked = 0;
   uint32_t n_cascade = 0;
};

void fuzz(uint32_t seed, coverage &cov) {
   constexpr uint32_t CAP = 64;
   constexpr uint32_t N_SEQ = 6;
   std::mt19937 rng{seed};
   ns::kv_ledger l{CAP};
   cell_model m;
   m.refs.resize(CAP);

   const auto pick_pin = [&] { return std::next(m.pins.begin(), rng() % m.pins.size()); };

   for (int i = 0; i < 4000; i++) {
      const auto seq = static_cast<ns::seq_id>(rng() % N_SEQ);
      const auto it = m.seqs.find(seq);
      const auto op = rng() % 8;

      if (op == 0 && !m.pins.empty()) {
         const auto pin = pick_pin();
         const uint32_t before = m.used();
         const uint32_t want = l.reclaimable(pin->first);
         m.drop(pin->second.cells);
         const uint32_t freed = before - m.used();
         CHECK(want == freed);
         CHECK(l.unpin(pin->first) == freed);
         cov.n_blocked += freed == 0;
         cov.n_cascade += freed > pin->second.len;
         m.pins.erase(pin);
      }
      else if (it == m.seqs.end()) {
         const uint32_t n = 1 + rng() % 24;
         std::optional<ns::seg_id> base;
         model_seq s{{}, 0, n};
         if (!m.pins.empty() && rng() % 4 != 0) {
            const auto pin = pick_pin();
            base = pin->first;
            s.cells = pin->second.cells;
            s.n_base = s.cells.size();
         }
         const bool fits = m.committed() + n <= CAP;
         CHECK(l.admit(seq, n, base) == fits);
         cov.n_reject += !fits;
         if (fits) {
            cov.n_shared += base.has_value();
            m.hold(s.cells);
            m.seqs.emplace(seq, s);
         }
      }
      else if (op < 5) {
         auto &s = it->second;
         const uint32_t n = rng() % (s.left + 1);
         l.append(seq, n);
         s.left -= n;
         for (uint32_t k = 0; k < n; k++) {
            s.cells.push_back(m.take());
         }
      }
      else if (op == 5) {
         auto &s = it->second;
         const uint32_t n_priv = s.cells.size() - s.n_base;
         if (n_priv > 0) {
            const uint32_t n = 1 + rng() % n_priv;
            const auto id = l.seal(seq, n);
            s.n_base += n;
            model_pin pin{{s.cells.begin(), s.cells.begin() + s.n_base}, n};
            m.hold(pin.cells);
            CHECK(l.seg_end(id) == s.n_base);
            m.pins.emplace(id, pin);
         }
      }
      else {
         const uint32_t before = m.committed();
         const model_seq s = it->second;
         m.drop(s.cells);
         m.seqs.erase(it);
         CHECK(l.release(seq) == before - m.committed());
      }

      CHECK(l.used() == m.used());
      CHECK(l.committed() == m.committed());
      CHECK(l.used() <= l.committed() && l.committed() <= l.cap());
      for (const auto &[id, s] : m.seqs) {
         CHECK(l.seq_len(id) == s.cells.size());
      }
   }
}

}

int main() {
   test_reservation();
   test_shared_prefix_counts_once();
   test_nested_segments();
   test_misuse_keeps_state();

   coverage cov;
   for (uint32_t seed = 0; seed < 50; seed++) {
      fuzz(seed, cov);
   }
   std::printf("reject=%u shared=%u blocked=%u cascade=%u\n", cov.n_reject, cov.n_shared,
               cov.n_blocked, cov.n_cascade);
   CHECK(cov.n_reject > 0 && cov.n_shared > 0 && cov.n_blocked > 0 && cov.n_cascade > 0);
   return 0;
}
