#include "check.h"
#include "kv_ledger.h"
#include "llama_util.h"

#include <cstdio>
#include <filesystem>

namespace {

constexpr int SKIP = 77;
constexpr uint32_t N_CTX = 256;
constexpr uint32_t N_SEQ = 8;
constexpr ns::seq_id PIN_A = 4;
constexpr ns::seq_id PIN_B = 5;
constexpr ns::seq_id PROBE = 7;
constexpr ns::seq_id FAR_A = 200;
constexpr ns::seq_id FAR_B = 255;
constexpr llama_token TOK = 100;
constexpr uint64_t META_MAX = 64;

struct rig {
   llama_context *ctx;
   llama_batch_ext *batch;
   ns::kv_ledger l;
   uint32_t n_probes = 0;

   int decode(ns::seq_id seq, uint32_t pos, uint32_t n) {
      llama_batch_ext_clear(batch);
      for (uint32_t i = 0; i < n; i++) {
         CHECK(ns::push(batch, seq, TOK, static_cast<llama_pos>(pos + i), false));
      }
      return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
   }

   void grow(ns::seq_id seq, uint32_t n) {
      CHECK(decode(seq, l.seq_len(seq), n) == 0);
      l.append(seq, n);
   }

   void share(ns::seq_id src, ns::seq_id dst, uint32_t n) { share(src, dst, 0, n); }

   void share(ns::seq_id src, ns::seq_id dst, uint32_t p0, uint32_t p1) {
      llama_memory_seq_cp(llama_get_memory(ctx), src, dst, static_cast<llama_pos>(p0),
                          static_cast<llama_pos>(p1));
   }

   void cut(ns::seq_id seq, uint32_t p0, uint32_t p1) {
      CHECK(llama_memory_seq_rm(llama_get_memory(ctx), seq, static_cast<llama_pos>(p0),
                                static_cast<llama_pos>(p1)));
   }

   void drop(ns::seq_id seq) {
      CHECK(llama_memory_seq_rm(llama_get_memory(ctx), seq, -1, -1));
   }

   void probe() {
      const uint32_t n_free = l.cap() - l.used();
      CHECK(n_free > 0 && n_free < llama_n_batch(ctx));
      CHECK(decode(PROBE, 0, n_free + 1) == 1);
      CHECK(llama_memory_seq_pos_max(llama_get_memory(ctx), PROBE) == -1);
      CHECK(decode(PROBE, 0, n_free) == 0);
      drop(PROBE);
      n_probes++;
   }
};

void run(rig &r) {
   auto &l = r.l;

   CHECK(l.admit(0, 80));
   r.grow(0, 64);
   r.probe();

   const auto a = l.seal(0, 64);
   r.share(0, PIN_A, 64);
   r.probe();

   for (ns::seq_id s = 1; s < 4; s++) {
      CHECK(l.admit(s, 30, a));
      r.share(PIN_A, s, l.seg_end(a));
      r.grow(s, 10);
   }
   CHECK(l.used() == 94);
   r.probe();

   const auto b = l.seal(1, 10);
   r.share(1, PIN_B, l.seg_end(b));
   r.grow(1, 7);
   CHECK(l.used() == 101);
   r.probe();

   l.release(2);
   r.drop(2);
   CHECK(l.used() == 91);
   r.probe();

   l.release(0);
   r.drop(0);
   l.unpin(a);
   r.drop(PIN_A);
   CHECK(l.used() == 91);
   r.probe();

   l.release(1);
   r.drop(1);
   CHECK(l.used() == 84);
   r.probe();

   CHECK(l.admit(2, 20, b));
   r.share(PIN_B, 2, l.seg_end(b));
   r.grow(2, 20);
   l.unpin(b);
   r.drop(PIN_B);
   CHECK(l.used() == 104);
   r.probe();

   l.release(2);
   r.drop(2);
   CHECK(l.used() == 74);
   r.probe();

   l.release(3);
   r.drop(3);
   CHECK(l.used() == 0);

   CHECK(l.admit(0, 60));
   r.grow(0, 60);
   const auto tail = l.seal(0, 60);
   r.share(0, FAR_A, 0, 60);
   l.release(0);
   r.drop(0);
   r.probe();

   const auto head = l.split(tail, 25);
   r.share(FAR_A, FAR_B, 0, 25);
   CHECK(l.used() == 60);
   r.probe();

   CHECK(l.admit(1, 50));
   r.grow(1, 40);
   CHECK(l.used() == 100);
   CHECK(l.rebase(1, head) == 25);
   r.cut(1, 0, 25);
   r.share(FAR_B, 1, 0, 25);
   CHECK(l.used() == 75 && l.seq_len(1) == 40);
   r.probe();
   r.grow(1, 10);
   r.probe();

   CHECK(l.admit(2, 70));
   r.grow(2, 10);
   CHECK(l.rebase(2, tail) == 60);
   r.cut(2, 0, 60);
   r.share(FAR_A, 2, 0, 60);
   CHECK(l.seq_len(2) == 60);
   r.grow(2, 10);
   r.probe();

   l.release(1);
   r.drop(1);
   l.release(2);
   r.drop(2);
   CHECK(l.unpin(tail) == 35);
   r.drop(FAR_A);
   r.probe();
   CHECK(l.unpin(head) == 25);
   r.drop(FAR_B);
   CHECK(l.used() == 0);

   CHECK(r.decode(PROBE, 0, l.cap()) == 0);
   CHECK(r.decode(PROBE, l.cap(), 1) == 1);
}

void check_cell_bytes(rig &r, const llama_model *model) {
   r.drop(PROBE);
   CHECK(r.decode(PROBE, 0, 64) == 0);
   const uint64_t half = llama_state_seq_get_size(r.ctx, PROBE);
   CHECK(r.decode(PROBE, 64, 64) == 0);
   const uint64_t full = llama_state_seq_get_size(r.ctx, PROBE);
   const uint64_t cell = ns::cell_bytes(model);
   const uint64_t real = (full - half) / 64;
   std::printf("cell=%llu real=%llu\n", static_cast<unsigned long long>(cell),
               static_cast<unsigned long long>(real));
   CHECK(cell > 0 && real >= cell && real < cell + META_MAX);
   r.drop(PROBE);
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
   const auto ctx = ns::make_ctx(model.get(), N_CTX, N_CTX, N_SEQ);
   CHECK(ctx);
   const ns::batch_ptr batch{llama_batch_ext_init(ctx.get())};
   CHECK(batch);

   rig r{ctx.get(), batch.get(), ns::kv_ledger{llama_n_ctx(ctx.get())}};
   run(r);
   check_cell_bytes(r, model.get());
   std::printf("cap=%u probes=%u\n", r.l.cap(), r.n_probes);
   return 0;
}
