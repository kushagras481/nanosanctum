#include "check.h"
#include "fake_codec.h"
#include "fake_gen.h"
#include "net.h"
#include "serve.h"

#include <nlohmann/json.hpp>

#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace std::chrono_literals;

constexpr ns::token HOLD = 600;
constexpr ns::token LATE = 650;
constexpr ns::token FAIL = 700;
constexpr uint32_t HALF = 100000;
constexpr unsigned MAX_LIFE_S = 60;
constexpr auto POLLS = 250ms;
constexpr const char *TEXT = "/v1/completions";
constexpr const char *ERROR = "engine failed: step broke\n";

bool has_tok(const toks &t, ns::token tok) { return std::ranges::find(t, tok) != t.end(); }

class ctl_gen : public fake_gen {
public:
   explicit ctl_gen(int ctl) : ctl_{ctl} {}

   std::optional<ns::req_id> submit(toks t, uint32_t n_gen, bool ignore_eog) override {
      hold_ |= has_tok(t, HOLD);
      late_ |= has_tok(t, LATE);
      if (has_tok(t, FAIL)) {
         set_fault(fault::step);
      }
      return fake_gen::submit(std::move(t), n_gen, ignore_eog);
   }

   std::vector<ns::event> step() override {
      n_step_++;
      if (hold_ || (late_ && n_step_ == HALF)) {
         std::printf("step\n");
         std::fflush(stdout);
         char c;
         CHECK(read(ctl_, &c, 1) == 1);
      }
      return fake_gen::step();
   }

private:
   int ctl_;
   bool hold_ = false;
   bool late_ = false;
   uint32_t n_step_ = 0;
};

int child(int ctl, int early) {
   alarm(MAX_LIFE_S);
   ns::block_signals();
   if (early != 0) {
      kill(getpid(), early);
   }
   ctl_gen gen{ctl};
   const fake_codec cdc;
   ns::http_cfg cfg;
   cfg.model = "m";
   cfg.port = 0;
   return ns::serve(gen, cdc, 4, cfg, LONG) ? 0 : 1;
}

class proc {
public:
   explicit proc(int early = 0) {
      int out[2];
      int ctl[2];
      CHECK(pipe(out) == 0 && pipe(ctl) == 0);
      pid_ = fork();
      CHECK(pid_ >= 0);
      if (pid_ == 0) {
         close(out[0]);
         close(ctl[1]);
         CHECK(dup2(out[1], STDOUT_FILENO) >= 0 && dup2(out[1], STDERR_FILENO) >= 0);
         close(out[1]);
         std::exit(child(ctl[0], early));
      }
      close(out[1]);
      close(ctl[0]);
      out_ = out[0];
      ctl_ = ctl[1];
      const std::string_view on = "listening on 127.0.0.1:";
      const auto line = read_line();
      CHECK(line.starts_with(on));
      port_ = std::stoi(line.substr(on.size()));
   }
   ~proc() {
      CHECK(pid_ == 0);
      close(out_);
      close(ctl_);
   }
   proc(const proc &) = delete;
   proc &operator=(const proc &) = delete;

   int port() const { return port_; }

   std::string read_line() {
      std::string s;
      char c;
      while (read(out_, &c, 1) == 1 && c != '\n') {
         s += c;
      }
      return s;
   }

   std::string read_rest() {
      std::string s;
      char c;
      while (read(out_, &c, 1) == 1) {
         s += c;
      }
      return s;
   }

   void send(int sig) { CHECK(kill(pid_, sig) == 0); }

   void free_step() { CHECK(write(ctl_, "x", 1) == 1); }

   bool running() { return pid_ != 0 && !ended(); }

   int wait() {
      until([&] { return ended(); });
      return st_;
   }

   bool exited(int code) {
      const int st = wait();
      return WIFEXITED(st) && WEXITSTATUS(st) == code;
   }

   bool killed(int sig) {
      const int st = wait();
      return WIFSIGNALED(st) && WTERMSIG(st) == sig;
   }

private:
   bool ended() {
      if (pid_ != 0 && waitpid(pid_, &st_, WNOHANG) == pid_) {
         pid_ = 0;
      }
      return pid_ == 0;
   }

   pid_t pid_;
   int out_;
   int ctl_;
   int port_;
   int st_ = 0;
};

std::string health(const proc &p) {
   raw c{p.port()};
   c.get("/health");
   return c.read_all();
}

void wait_stopping(const proc &p) {
   until([&] { return has(health(p), "server_stopped"); });
}

void test_signal() {
   for (const int sig : {SIGINT, SIGTERM}) {
      proc p;
      CHECK(health(p).starts_with("HTTP/1.1 200"));
      p.send(sig);
      CHECK(p.exited(0));
      CHECK(p.read_rest().empty());
   }
}

void test_early() {
   for (const int sig : {SIGINT, SIGTERM}) {
      proc p{sig};
      CHECK(p.exited(0));
      CHECK(p.read_rest().empty());
   }
}

void test_stream() {
   proc p;
   raw a{p.port()};
   a.post(TEXT, req(HOLD, 100, true));
   CHECK(p.read_line() == "step");
   p.free_step();
   a.read_until("\"token_ids\":[600]");
   CHECK(p.read_line() == "step");
   p.send(SIGTERM);
   wait_stopping(p);
   CHECK(p.running());
   p.free_step();
   const auto &out = a.read_all();
   CHECK(out.starts_with("HTTP/1.1 200"));
   CHECK(has(out, "server_stopped") && !has(out, "[DONE]"));
   CHECK(out.ends_with("\r\n0\r\n\r\n"));
   CHECK(p.exited(0));
   CHECK(p.read_rest().empty());
}

void test_grace() {
   proc p;
   raw a{p.port()};
   a.post(TEXT, req(LATE, 2 * HALF, true));
   CHECK(p.read_line() == "step");
   std::this_thread::sleep_for(POLLS);
   p.send(SIGTERM);
   wait_stopping(p);
   p.free_step();
   std::this_thread::sleep_for(POLLS);
   CHECK(p.running());
   const auto &out = a.read_all();
   CHECK(has(out, "server_stopped") && !has(out, "[DONE]"));
   CHECK(out.ends_with("\r\n0\r\n\r\n"));
   CHECK(p.exited(0));
}

void test_force() {
   for (const auto &[one, two] : {std::pair{SIGTERM, SIGINT}, std::pair{SIGINT, SIGTERM}}) {
      proc p;
      raw a{p.port()};
      a.post(TEXT, req(HOLD, 100, true));
      CHECK(p.read_line() == "step");
      p.send(one);
      wait_stopping(p);
      CHECK(p.running());
      p.send(two);
      CHECK(p.killed(two));
   }
}

void test_failure() {
   proc p;
   raw a{p.port()};
   a.post(TEXT, req(FAIL, 1));
   const auto &out = a.read_all();
   CHECK(out.starts_with("HTTP/1.1 500") && has(out, "engine_failed"));
   CHECK(p.exited(1));
   CHECK(p.read_rest() == ERROR);
}

void test_fail_on_stop() {
   proc p;
   raw a{p.port()};
   auto body = req(HOLD, 100, true);
   body["prompt"].push_back(FAIL);
   a.post(TEXT, body);
   CHECK(p.read_line() == "step");
   p.send(SIGTERM);
   wait_stopping(p);
   p.free_step();
   CHECK(a.read_all().starts_with("HTTP/1.1 500"));
   CHECK(p.exited(1));
   CHECK(p.read_rest() == ERROR);
}

void test_signal_after_failure() {
   for (const int sig : {SIGINT, SIGTERM}) {
      proc p;
      std::optional<raw> slow{std::in_place, p.port()};
      slow->post(TEXT, req(SAFE, 2 * HALF, true));
      slow->read_until("\"token_ids\":[500]");
      {
         raw a{p.port()};
         a.post(TEXT, req(SAFE, 2 * HALF));
         a.read_until("total_tokens");
      }
      raw b{p.port()};
      b.post(TEXT, req(FAIL, 1));
      CHECK(b.read_all().starts_with("HTTP/1.1 500"));
      std::this_thread::sleep_for(POLLS);
      p.send(sig);
      std::this_thread::sleep_for(POLLS);
      CHECK(p.running());
      slow.reset();
      CHECK(p.exited(1));
      CHECK(p.read_rest() == ERROR);
   }
}

}

int main() {
   test_signal();
   test_early();
   test_stream();
   test_grace();
   test_force();
   test_failure();
   test_fail_on_stop();
   test_signal_after_failure();
   return 0;
}
