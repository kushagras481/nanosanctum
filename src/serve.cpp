#include "serve.h"

#include <signal.h>
#include <unistd.h>

#include <cstdio>
#include <initializer_list>
#include <stdexcept>

namespace ns {

namespace {

constexpr int FAILED = SIGUSR1;

sigset_t sig_set(std::initializer_list<int> sigs) {
   sigset_t set;
   sigemptyset(&set);
   for (const int sig : sigs) {
      sigaddset(&set, sig);
   }
   return set;
}

void mask(int how, const sigset_t &set) {
   if (pthread_sigmask(how, &set, nullptr) != 0) {
      throw std::runtime_error("failed to change the signal mask");
   }
}

}

void block_signals() { mask(SIG_BLOCK, sig_set({SIGINT, SIGTERM, FAILED})); }

bool serve(gen &g, const codec &cdc, size_t max_jobs, const http_cfg &cfg,
           std::chrono::milliseconds grace) {
   runner run{g, max_jobs, [] { kill(getpid(), FAILED); }};
   http_server srv{run, cdc, cfg};
   std::printf("listening on %s:%d\n", cfg.host.c_str(), srv.port());
   std::fflush(stdout);

   const auto wake = sig_set({SIGINT, SIGTERM, FAILED});
   int sig = 0;
   if (sigwait(&wake, &sig) != 0) {
      throw std::runtime_error("failed to wait for a signal");
   }
   if (sig != FAILED) {
      mask(SIG_UNBLOCK, sig_set({SIGINT, SIGTERM}));
   }
   srv.stop(grace);
   if (run.state() == job_st::failed) {
      std::fprintf(stderr, "engine failed: %s\n", run.error().c_str());
      return false;
   }
   return true;
}

}
