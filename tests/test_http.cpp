#include "check.h"
#include "fake_codec.h"
#include "fake_gen.h"
#include "http.h"
#include "net.h"
#include "runner.h"

#include "cpp-httplib/httplib.h"
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace std::chrono_literals;
using ns::job_st;
using json = nlohmann::json;

constexpr uint32_t MAX_GEN = 1 << 30;
constexpr size_t MAX_BODY = 4096;
constexpr auto POLLS = 250ms;
constexpr const char *TEXT = "/v1/completions";
constexpr const char *CHAT = "/v1/chat/completions";
constexpr const char *JSON = "application/json";

class lim_gen : public fake_gen {
public:
   using fake_gen::fake_gen;

   std::optional<ns::req_id> submit(toks t, uint32_t n_gen, bool ignore_eog) override {
      if (n_gen > MAX_GEN) {
         return std::nullopt;
      }
      return fake_gen::submit(std::move(t), n_gen, ignore_eog);
   }
};

ns::http_cfg make_cfg(int port) {
   ns::http_cfg cfg;
   cfg.model = "m";
   cfg.port = port;
   cfg.max_body = MAX_BODY;
   return cfg;
}

struct fixture {
   explicit fixture(bool gated = false, size_t max_jobs = 4)
       : gen{gated}, run{gen, max_jobs, [this] { n_fail++; }}, srv{run, cdc, make_cfg(0)} {}
   ~fixture() { gen.open(); }

   std::atomic<int> n_fail = 0;
   lim_gen gen;
   fake_codec cdc;
   ns::runner run;
   ns::http_server srv;
};

httplib::Result post(const fixture &f, const char *path, const std::string &body,
                     const char *type = JSON) {
   httplib::Client c{"127.0.0.1", f.srv.port()};
   c.set_read_timeout(LONG);
   return c.Post(path, body, type);
}

httplib::Result post(const fixture &f, const char *path, const json &body) {
   return post(f, path, body.dump());
}

httplib::Result get(const fixture &f, const char *path) {
   httplib::Client c{"127.0.0.1", f.srv.port()};
   c.set_read_timeout(LONG);
   return c.Get(path);
}

json ok(const httplib::Result &r) {
   CHECK(r);
   CHECK(r->status == 200);
   CHECK(r->get_header_value("Connection") == "close");
   CHECK(r->get_header_value("Content-Type") == JSON);
   return json::parse(r->body);
}

void check_err(const httplib::Result &r, int status, const json &code, const json &param) {
   CHECK(r);
   CHECK(r->status == status);
   CHECK(r->get_header_value("Content-Type") == JSON);
   const auto e = json::parse(r->body).at("error");
   CHECK(!e.at("message").get<std::string>().empty());
   CHECK(e.at("type") == (status < 500 ? "invalid_request_error" : "server_error"));
   CHECK(e.at("code") == code);
   CHECK(e.at("param") == param);
}

std::vector<std::string> events(const httplib::Result &r) {
   CHECK(r);
   CHECK(r->status == 200);
   CHECK(r->get_header_value("Content-Type") == "text/event-stream");
   CHECK(r->get_header_value("Cache-Control") == "no-cache");
   CHECK(r->get_header_value("Connection") == "close");
   std::vector<std::string> out;
   size_t i = 0;
   while (i < r->body.size()) {
      const auto end = r->body.find("\n\n", i);
      CHECK(end != std::string::npos);
      CHECK(r->body.compare(i, 6, "data: ") == 0);
      out.push_back(r->body.substr(i + 6, end - i - 6));
      i = end + 2;
   }
   return out;
}

void test_info() {
   const fixture f;
   CHECK(ok(get(f, "/health")) == json({{"status", "ok"}}));
   const auto list = ok(get(f, "/v1/models"));
   CHECK(list.at("data").size() == 1);
   CHECK(list.at("data")[0].at("id") == "m");
   check_err(get(f, "/nope"), 404, nullptr, nullptr);
}

void test_stats() {
   fixture f{true};
   auto s = ok(get(f, "/stats"));
   CHECK(s.size() == 14);
   CHECK(s.at("cells") == 100 && s.at("active") == 0 && s.at("hit") == 0);
   CHECK(s.at("jobs") == 0 && s.at("max_jobs") == 4);
   for (const char *k : {"used", "reserved", "idle", "shared", "waiting", "nodes", "skip",
                         "dedup", "evict"}) {
      CHECK(s.at(k) == 0);
   }
   raw a{f.srv.port()};
   a.post(TEXT, req(SAFE, 3, true));
   f.gen.wait_in_step();
   const auto beg = std::chrono::steady_clock::now();
   check_err(get(f, "/stats"), 503, nullptr, nullptr);
   CHECK(std::chrono::steady_clock::now() - beg >= 2s);
   f.gen.open();
   CHECK(has(a.read_all(), "[DONE]"));
   until([&] { return f.run.n_jobs() == 0; });
   s = ok(get(f, "/stats"));
   CHECK(s.at("active") == 0 && s.at("hit") == 1 && s.at("jobs") == 0);
}

void test_bad() {
   fixture f;
   const auto body = req(0, 1).dump();
   check_err(post(f, TEXT, body, "text/plain"), 415, nullptr, nullptr);
   check_err(post(f, TEXT, body, "application/jsonx"), 415, nullptr, nullptr);
   check_err(post(f, TEXT, body, "application/x-www-form-urlencoded"), 415, nullptr, nullptr);
   ok(post(f, TEXT, body, "Application/JSON ; charset=utf-8"));

   check_err(post(f, TEXT, std::string{"{"}), 400, nullptr, nullptr);
   check_err(post(f, TEXT, {{"prompt", "a"}, {"top_p", 1}}), 400, nullptr, "top_p");
   check_err(post(f, CHAT, {{"prompt", "a"}}), 400, nullptr, "prompt");
   check_err(post(f, TEXT, {{"prompt", ""}}), 400, nullptr, "prompt");
   check_err(post(f, TEXT, req(N_VOCAB, 1)), 400, nullptr, "prompt");
   CHECK(f.gen.n_submit() == 1);
   ok(post(f, TEXT, req(N_VOCAB - 1, 1)));

   auto named = req(0, 1);
   named["model"] = "other";
   check_err(post(f, TEXT, named), 404, "model_not_found", "model");
   named["model"] = "m";
   ok(post(f, TEXT, named));

   check_err(post(f, TEXT, req(0, MAX_GEN + 1)), 400, "context_length_exceeded", "prompt");
   check_err(post(f, TEXT, req(0, MAX_GEN + 1, true)), 400, "context_length_exceeded", "prompt");
   const json msgs = {{{"role", "user"}, {"content", "hi"}}};
   check_err(post(f, CHAT, {{"messages", msgs}, {"max_tokens", MAX_GEN + 1}}), 400,
             "context_length_exceeded", "messages");

   const auto fill = [](size_t n) {
      auto s = req(0, 1).dump();
      s.resize(n, ' ');
      return s;
   };
   ok(post(f, TEXT, fill(MAX_BODY)));
   check_err(post(f, TEXT, fill(MAX_BODY + 1)), 413, nullptr, nullptr);
   until([&] { return f.run.n_jobs() == 0; });
   CHECK(f.gen.n_cancel() == 0);
}

void test_whole() {
   const fixture f;
   auto r = ok(post(f, TEXT, req(2, 3)));
   CHECK(r.at("object") == "text_completion");
   CHECK(r.at("model") == "m");
   CHECK(r.at("choices")[0].at("text") == "cde");
   CHECK(r.at("choices")[0].at("token_ids") == json({2, 3, 4}));
   CHECK(r.at("prompt_token_ids") == json({2}));
   CHECK(r.at("choices")[0].at("finish_reason") == "length");
   CHECK(r.at("usage").at("prompt_tokens") == 1);
   CHECK(r.at("usage").at("completion_tokens") == 3);
   CHECK(r.at("usage").at("prompt_tokens_details").at("cached_tokens") == 2);
   const auto id = r.at("id").get<std::string>();
   CHECK(id.starts_with("cmpl-"));

   r = ok(post(f, TEXT, {{"prompt", "AB"}, {"return_token_ids", true}}));
   CHECK(r.at("id") != id);
   CHECK(r.at("choices")[0].at("text") == "nopq");
   CHECK(r.at("choices")[0].at("token_ids") == json({65, 66, 67, 68, 69}));
   CHECK(r.at("prompt_token_ids") == json({65, 66}));
   CHECK(r.at("choices")[0].at("finish_reason") == "stop");
   CHECK(r.at("usage").at("prompt_tokens") == 2);
   CHECK(r.at("usage").at("completion_tokens") == 5);

   r = ok(post(f, TEXT, req(EURO, 4)));
   CHECK(r.at("choices")[0].at("text") == "€x�");

   const json msgs = {{{"role", "user"}, {"content", "hi"}}};
   r = ok(post(f, CHAT, {{"messages", msgs}, {"max_tokens", 2}}));
   CHECK(r.at("id").get<std::string>().starts_with("chatcmpl-"));
   CHECK(r.at("object") == "chat.completion");
   CHECK(r.at("choices")[0].at("message") ==
         json({{"role", "assistant"}, {"content", "cd"}}));
   CHECK(r.at("usage").at("prompt_tokens") == 3);
   CHECK(!r.contains("prompt_token_ids") && !r.at("choices")[0].contains("token_ids"));
   r = ok(post(f, CHAT, {{"messages", msgs}, {"max_tokens", 2}, {"return_token_ids", true}}));
   CHECK(r.at("prompt_token_ids") == json({EURO + 40, 'h', 'i'}));
   CHECK(r.at("choices")[0].at("token_ids") == json({EURO + 40, EURO + 41}));

   check_err(post(f, TEXT, req(BAD - 1, 3)), 500, nullptr, nullptr);
   until([&] { return f.run.n_jobs() == 0; });
}

void test_stream() {
   const fixture f;
   auto body = req(2, 3, true);
   body["stream_options"] = {{"include_usage", true}};
   auto evs = events(post(f, TEXT, body));
   CHECK(evs.size() == 6);
   for (int i = 0; i < 3; i++) {
      const auto c = json::parse(evs[i]).at("choices")[0];
      CHECK(c.at("text") == std::string(1, static_cast<char>('c' + i)));
      CHECK(c.at("token_ids") == json({2 + i}));
      CHECK(c.at("finish_reason").is_null());
   }
   CHECK(json::parse(evs[3]).at("choices")[0].at("finish_reason") == "length");
   const auto use = json::parse(evs[4]).at("usage");
   CHECK(use.at("prompt_tokens") == 1);
   CHECK(use.at("completion_tokens") == 3);
   CHECK(use.at("prompt_tokens_details").at("cached_tokens") == 2);
   CHECK(evs[5] == "[DONE]");
   CHECK(json::parse(evs[0]).at("id") == json::parse(evs[4]).at("id"));
   CHECK(json::parse(evs[0]).at("prompt_token_ids") == json({2}));
   for (int i = 1; i < 5; i++) {
      CHECK(!json::parse(evs[i]).contains("prompt_token_ids"));
   }

   body["ignore_eos"] = false;
   body["max_tokens"] = 9;
   evs = events(post(f, TEXT, body));
   CHECK(evs.size() == 8);
   const auto last = json::parse(evs[4]).at("choices")[0];
   CHECK(last.at("text") == "");
   CHECK(last.at("token_ids") == json({6}));
   CHECK(json::parse(evs[5]).at("choices")[0].at("finish_reason") == "stop");

   evs = events(post(f, TEXT, req(EURO, 4, true)));
   CHECK(evs.size() == 6);
   const std::vector<std::string> txt{"", "€", "x", "", "�"};
   for (size_t i = 0; i < txt.size(); i++) {
      CHECK(json::parse(evs[i]).at("choices")[0].at("text") == txt[i]);
   }

   const json msgs = {{{"role", "user"}, {"content", "hi"}}};
   evs = events(post(f, CHAT, {{"messages", msgs}, {"max_tokens", 2}, {"stream", true}}));
   CHECK(evs.size() == 4);
   CHECK(json::parse(evs[0]).at("choices")[0].at("delta") ==
         json({{"role", "assistant"}, {"content", "c"}}));
   CHECK(json::parse(evs[1]).at("choices")[0].at("delta") == json({{"content", "d"}}));
   CHECK(evs[3] == "[DONE]");
   CHECK(!json::parse(evs[0]).contains("prompt_token_ids"));
   evs = events(post(f, CHAT, {{"messages", msgs}, {"max_tokens", 2}, {"stream", true},
                               {"return_token_ids", true}}));
   CHECK(evs.size() == 4);
   CHECK(json::parse(evs[0]).at("prompt_token_ids") == json({EURO + 40, 'h', 'i'}));
   CHECK(json::parse(evs[0]).at("choices")[0].at("token_ids") == json({EURO + 40}));
   CHECK(!json::parse(evs[1]).contains("prompt_token_ids"));

   evs = events(post(f, TEXT, req(BAD - 1, MAX_GEN, true)));
   CHECK(!evs.empty());
   CHECK(json::parse(evs.back()).at("error").at("type") == "server_error");
   until([&] { return f.run.n_jobs() == 0; });
}

void test_first_token() {
   fixture f{true};
   raw a{f.srv.port()};
   auto body = req(0, 2, true);
   body["stream_options"] = {{"include_usage", true}};
   a.post(TEXT, body);
   f.gen.wait_in_step();
   f.gen.free_steps(1);
   CHECK(!has(a.read_until("\"token_ids\":[0]"), "\"token_ids\":[1]"));
   f.gen.wait_in_step();
   f.gen.free_steps(1);
   const auto &out = a.read_all();
   CHECK(has(out, "\"completion_tokens\":2"));
   CHECK(has(out, "[DONE]"));
   CHECK(has(out, "Connection: close"));
}

void test_whole_steps() {
   fixture f{true};
   raw a{f.srv.port()};
   a.post(TEXT, req(0, 2));
   f.gen.wait_in_step();
   f.gen.free_steps(1);
   f.gen.wait_in_step();
   std::this_thread::sleep_for(POLLS);
   f.gen.free_steps(1);
   const auto &out = a.read_all();
   CHECK(has(out, "\"token_ids\":[0,1]"));
   CHECK(has(out, "\"completion_tokens\":2"));
   CHECK(has(out, "Connection: close"));
}

void test_busy() {
   fixture f{true, 2};
   raw a{f.srv.port()};
   raw b{f.srv.port()};
   a.post(TEXT, req(0, 2, true));
   f.gen.wait_in_step();
   b.post(TEXT, req(0, 2));
   until([&] { return f.run.n_jobs() == 2; });
   check_err(post(f, TEXT, req(0, 1)), 503, "server_busy", nullptr);
   check_err(post(f, TEXT, req(0, 1, true)), 503, "server_busy", nullptr);
   ok(get(f, "/health"));
   f.gen.open();
   CHECK(has(a.read_all(), "[DONE]"));
   CHECK(b.read_all().starts_with("HTTP/1.1 200"));
   until([&] { return f.run.n_jobs() == 0; });
   ok(post(f, TEXT, req(0, 1)));
}

void test_reuse() {
   const fixture f{false, 1};
   for (int i = 0; i < 500; i++) {
      const bool stream = i % 4 != 0;
      raw c{f.srv.port()};
      c.post(TEXT, req(0, 1 + i % 3, stream));
      const auto &out = c.read_until(stream ? "[DONE]" : "total_tokens");
      CHECK(f.run.n_jobs() == 0);
      CHECK(out.starts_with("HTTP/1.1 200"));
   }
}

void test_disconnect() {
   for (const bool stream : {false, true}) {
      fixture f{true};
      raw a{f.srv.port()};
      a.post(TEXT, req(SAFE, MAX_GEN, stream));
      f.gen.wait_in_step();
      std::this_thread::sleep_for(POLLS);
      a.end_send();
      CHECK(a.read_all().starts_with("HTTP/1.1 400"));
      CHECK(f.gen.n_cancel() == 0);
      f.gen.open();
      f.gen.wait_cancels(1);
      until([&] { return f.run.n_jobs() == 0; });
   }
   {
      fixture f{true};
      {
         raw a{f.srv.port()};
         a.post(TEXT, req(SAFE, MAX_GEN, true));
         f.gen.wait_in_step();
         f.gen.free_steps(1);
         a.read_until("\"token_ids\":[500]");
         f.gen.wait_in_step();
      }
      f.gen.open();
      f.gen.wait_cancels(1);
      until([&] { return f.run.n_jobs() == 0; });
   }
   {
      fixture f{true};
      raw a{f.srv.port()};
      a.post(TEXT, req(SAFE, MAX_GEN));
      f.gen.wait_in_step();
      f.gen.free_steps(1);
      f.gen.wait_in_step();
      a.end_send();
      CHECK(a.read_all().starts_with("HTTP/1.1 400"));
      f.gen.open();
      f.gen.wait_cancels(1);
   }
   {
      fixture f;
      raw a{f.srv.port()};
      a.post(TEXT, req(SAFE, MAX_GEN));
      a.end_send();
      CHECK(a.read_all().starts_with("HTTP/1.1 400"));
      f.gen.wait_cancels(1);
   }
}

void test_slow_client() {
   constexpr int HALF = 100000;
   fixture f{true};
   {
      raw a{f.srv.port()};
      a.post(TEXT, req(SAFE, 2 * HALF, true));
      f.gen.wait_in_step();
      f.gen.free_steps(HALF);
      f.gen.wait_in_step();
      f.gen.open();
      until([&] { return f.gen.idle(); });
      CHECK(f.run.n_jobs() == 1);
      CHECK(ok(post(f, TEXT, req(0, 3))).at("choices")[0].at("text") == "abc");
      a.read_until("\"token_ids\":[" + std::to_string(SAFE + HALF) + "]");
      CHECK(f.run.n_jobs() == 1);
   }
   until([&] { return f.run.n_jobs() == 0; });
}

void test_port() {
   fixture f;
   bool threw = false;
   try {
      const ns::http_server other{f.run, f.cdc, make_cfg(f.srv.port())};
   }
   catch (const std::runtime_error &) {
      threw = true;
   }
   CHECK(threw);
   CHECK(f.run.state() == job_st::live);
   ok(get(f, "/health"));

   const int port = f.srv.port();
   f.srv.stop(LONG);
   lim_gen g;
   ns::runner run{g, 1};
   const ns::http_server next{run, f.cdc, make_cfg(port)};
   CHECK(next.port() == port);
}

void test_failure() {
   fixture f{true};
   raw a{f.srv.port()};
   raw b{f.srv.port()};
   a.post(TEXT, req(SAFE, MAX_GEN, true));
   f.gen.wait_in_step();
   f.gen.free_steps(1);
   a.read_until("\"token_ids\":[500]");
   f.gen.wait_in_step();
   b.post(TEXT, req(SAFE, MAX_GEN, true));
   until([&] { return f.run.n_jobs() == 2; });
   std::this_thread::sleep_for(POLLS);
   f.gen.set_fault(fault::step);
   f.gen.free_steps(1);

   const auto &out = a.read_all();
   CHECK(out.starts_with("HTTP/1.1 200"));
   CHECK(has(out, "engine_failed") && !has(out, "[DONE]"));
   CHECK(out.ends_with("\r\n0\r\n\r\n"));
   CHECK(b.read_all().starts_with("HTTP/1.1 500"));
   until([&] { return f.n_fail == 1; });
   check_err(get(f, "/health"), 500, "engine_failed", nullptr);
   check_err(get(f, "/stats"), 500, "engine_failed", nullptr);
   check_err(post(f, TEXT, req(0, 1)), 500, "engine_failed", nullptr);
   ok(get(f, "/v1/models"));
}

void test_stop() {
   fixture f{true};
   raw a{f.srv.port()};
   raw b{f.srv.port()};
   a.post(TEXT, req(SAFE, MAX_GEN, true));
   f.gen.wait_in_step();
   f.gen.free_steps(1);
   a.read_until("\"token_ids\":[500]");
   f.gen.wait_in_step();
   b.post(TEXT, req(SAFE, MAX_GEN));
   until([&] { return f.run.n_jobs() == 2; });

   std::thread thr{[&] { f.srv.stop(LONG); }};
   until([&] { return f.run.state() == job_st::stopped; });
   check_err(get(f, "/health"), 503, "server_stopped", nullptr);
   check_err(get(f, "/stats"), 503, "server_stopped", nullptr);
   check_err(post(f, TEXT, req(0, 1)), 503, "server_stopped", nullptr);
   f.gen.open();
   thr.join();

   const auto &out = a.read_all();
   CHECK(has(out, "server_stopped") && !has(out, "[DONE]"));
   CHECK(out.ends_with("\r\n0\r\n\r\n"));
   CHECK(b.read_all().starts_with("HTTP/1.1 503"));
   CHECK(!get(f, "/health"));
   CHECK(f.run.n_jobs() == 0);
   CHECK(f.n_fail == 0);
   f.srv.stop(LONG);
}

void test_drain() {
   fixture f;
   raw a{f.srv.port()};
   a.post(TEXT, req(SAFE, 200000, true));
   until([&] { return f.gen.n_submit() == 1 && f.gen.idle(); });
   std::thread thr{[&] { f.srv.stop(LONG); }};
   until([&] { return f.run.state() == job_st::stopped; });
   std::this_thread::sleep_for(POLLS);
   CHECK(f.run.n_jobs() == 1);
   check_err(get(f, "/health"), 503, "server_stopped", nullptr);
   const auto &out = a.read_all();
   CHECK(has(out, "[DONE]") && out.ends_with("\r\n0\r\n\r\n"));
   thr.join();
   CHECK(f.run.n_jobs() == 0);
}

void test_grace() {
   fixture f;
   std::optional<raw> a{std::in_place, f.srv.port()};
   a->post(TEXT, req(SAFE, 200000, true));
   until([&] { return f.gen.n_submit() == 1 && f.gen.idle(); });
   CHECK(f.run.n_jobs() == 1);
   const auto beg = std::chrono::steady_clock::now();
   std::thread thr{[&] { f.srv.stop(100ms); }};
   until([&] { return !get(f, "/health"); });
   CHECK(std::chrono::steady_clock::now() - beg < 2s);
   a.reset();
   thr.join();
   until([&] { return f.run.n_jobs() == 0; });
}

}

int main() {
   test_info();
   test_stats();
   test_bad();
   test_whole();
   test_stream();
   test_first_token();
   test_whole_steps();
   test_busy();
   test_reuse();
   test_disconnect();
   test_slow_client();
   test_port();
   test_failure();
   test_stop();
   test_drain();
   test_grace();
   return 0;
}
