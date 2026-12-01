#include "chat.h"
#include "engine.h"
#include "serve.h"
#include "server_opts.h"
#include "startup.h"
#include "usage.h"

#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <span>

namespace {

constexpr std::chrono::seconds GRACE{5};

}

int main(int argc, char **argv) try {
   const auto o = ns::parse_server_opts(std::span{argv, static_cast<size_t>(argc)}.subspan(1));
   if (!o) {
      std::fprintf(stderr, "usage: %s %s\n", argv[0], ns::SERVER_ARGS);
      return 2;
   }
   ns::block_signals();

   ns::print_mem("start");
   const ns::backend be;
   const auto model = ns::load_model(o->model.c_str());
   if (!model) {
      std::fprintf(stderr, "failed to load %s\n", o->model.c_str());
      return 1;
   }
   ns::print_mem("model");
   const ns::llama_codec cdc{llama_model_get_vocab(model.get())};
   ns::engine e{model.get(),
                {o->n_ctx, o->n_slots, o->n_batch, o->n_prefill, o->n_hold,
                 o->limit_mb * ns::MB, o->reserve_mb * ns::MB, o->join}};
   ns::print_mem("ctx");
   if (!ns::warm_up(e)) {
      std::fprintf(stderr, "the warm-up request doesn't fit\n");
      return 1;
   }
   ns::print_mem("warm");

   ns::meter m{e, e.sched()};
   ns::http_cfg http;
   http.model = std::filesystem::path{o->model}.stem().string();
   http.port = static_cast<int>(o->port);
   const bool ok = ns::serve(m, cdc, o->max_jobs, http, GRACE);
   std::printf("%s", m.use().report().c_str());
   std::fflush(stdout);
   ns::print_mem("end");
   return ok ? 0 : 1;
}
catch (const std::exception &e) {
   std::fprintf(stderr, "error: %s\n", e.what());
   return 1;
}
