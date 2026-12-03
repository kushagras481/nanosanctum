#include "http.h"

#include "api.h"
#include "utf8.h"

#include "cpp-httplib/httplib.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <exception>
#include <stdexcept>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace ns {

namespace {

using namespace std::chrono_literals;

constexpr const char *JSON = "application/json";
constexpr size_t N_SPARE = 4;
constexpr auto POLL = 100ms;
constexpr auto STOP_POLL = 5ms;
constexpr auto STATS_WAIT = 2s;

int64_t now() { return static_cast<int64_t>(std::time(nullptr)); }

bool is_json(const httplib::Request &req) {
   auto type = req.get_header_value("Content-Type");
   type.resize(std::min(type.find(';'), type.size()));
   while (!type.empty() && (type.back() == ' ' || type.back() == '\t')) {
      type.pop_back();
   }
   std::ranges::transform(type, type.begin(), [](unsigned char c) { return std::tolower(c); });
   return type == JSON;
}

void send(httplib::Response &res, const api_error &e) {
   res.status = e.status;
   res.set_content(e.body(), JSON);
}

const char *in_name(api_kind kind) { return kind == api_kind::text ? "prompt" : "messages"; }

api_error end_error(job_st st, api_kind kind) {
   switch (st) {
   case job_st::rejected:
      return {400, "the prompt and max_tokens don't fit in the context window", in_name(kind),
              "context_length_exceeded"};
   case job_st::busy:
      return {503, "too many requests in progress", {}, "server_busy"};
   case job_st::stopped:
      return {503, "the server is shutting down", {}, "server_stopped"};
   default:
      return {500, "the engine failed", {}, "engine_failed"};
   }
}

bool failed(job_st st) { return st != job_st::live && st != job_st::done; }

class reply {
public:
   reply(const codec &cdc, api_kind kind, api_fmt fmt, std::unique_ptr<job> j, size_t n_prompt)
       : cdc_{cdc}, kind_{kind}, fmt_{std::move(fmt)}, job_{std::move(j)} {
      use_.n_prompt = n_prompt;
   }

   void wait(const httplib::Request &req) {
      do {
         next();
         if (failed(up_.st)) {
            throw end_error(up_.st, kind_);
         }
         if (req.is_connection_closed()) {
            throw api_error{400, "the client closed the connection"};
         }
      } while (up_.toks.empty() && up_.st == job_st::live);
   }

   std::string whole(const httplib::Request &req) {
      std::string txt;
      std::vector<token> toks;
      while (true) {
         for (size_t i = 0; i < up_.toks.size(); i++) {
            txt += text(i);
            toks.push_back(up_.toks[i]);
         }
         if (up_.st == job_st::done) {
            txt += buf_.flush();
            return fmt_.whole(txt, toks, up_.eog, use_);
         }
         wait(req);
      }
   }

   bool pump(httplib::DataSink &sink) {
      std::string out;
      std::string end;
      try {
         for (size_t i = 0; i < up_.toks.size(); i++) {
            out += fmt_.piece(text(i), up_.toks[i]);
         }
         if (up_.st == job_st::done) {
            end = fmt_.finish(buf_.flush(), up_.eog, use_);
         }
         else if (failed(up_.st)) {
            end = sse(end_error(up_.st, kind_).body());
         }
      }
      catch (const std::exception &e) {
         std::fprintf(stderr, "stream failed: %s\n", e.what());
         end = sse(api_error{500, "failed to build the reply"}.body());
      }
      if (!sink.write(out.data(), out.size())) {
         return false;
      }
      if (end.empty()) {
         next();
         return true;
      }
      job_.reset();
      if (!sink.write(end.data(), end.size())) {
         return false;
      }
      sink.done();
      return true;
   }

private:
   void next() {
      up_ = job_->next(POLL);
      use_.n_cached = up_.n_cached;
      use_.n_out += up_.toks.size();
   }

   std::string text(size_t i) {
      if (up_.eog && i + 1 == up_.toks.size()) {
         return {};
      }
      const auto txt = cdc_.piece(up_.toks[i]);
      if (!txt) {
         throw std::runtime_error("failed to render token " + std::to_string(up_.toks[i]));
      }
      return buf_.push(*txt);
   }

   const codec &cdc_;
   api_kind kind_;
   api_fmt fmt_;
   std::unique_ptr<job> job_;
   api_usage use_;
   utf8_buf buf_;
   update up_;
};

}

struct http_server::impl {
   impl(runner &run, const codec &cdc, const http_cfg &cfg);

   std::vector<token> prompt(api_kind kind, api_req &req) const;
   void generate(api_kind kind, const httplib::Request &req, httplib::Response &res);

   runner &run;
   const codec &cdc;
   std::string model;
   int64_t t0 = now();
   std::atomic<uint64_t> n_req = 0;
   httplib::Server srv;
   int port = -1;
   std::thread thr;
};

http_server::impl::impl(runner &run, const codec &cdc, const http_cfg &cfg)
    : run{run}, cdc{cdc}, model{cfg.model} {
   srv.new_task_queue = [n = run.max_jobs() + N_SPARE] { return new httplib::ThreadPool(n); };
   srv.set_keep_alive_max_count(1);
   srv.set_payload_max_length(cfg.max_body);
   srv.set_tcp_nodelay(true);
   srv.set_socket_options(
      [](socket_t s) { httplib::set_socket_opt(s, SOL_SOCKET, SO_REUSEADDR, 1); });

   srv.set_exception_handler([](const auto &, auto &res, std::exception_ptr ep) {
      try {
         std::rethrow_exception(ep);
      }
      catch (const api_error &e) {
         send(res, e);
      }
      catch (const std::exception &e) {
         std::fprintf(stderr, "request failed: %s\n", e.what());
         send(res, {500, "internal error"});
      }
   });
   srv.set_error_handler([](const httplib::Request &, httplib::Response &res) {
      if (res.body.empty()) {
         send(res, {res.status, httplib::status_message(res.status)});
      }
   });

   srv.Get("/health", [this](const auto &, auto &res) {
      if (const auto st = this->run.state(); st != job_st::live) {
         throw end_error(st, api_kind::text);
      }
      res.set_content(R"({"status":"ok"})", JSON);
   });
   srv.Get("/stats", [this](const auto &, auto &res) {
      const auto s = this->run.stats(STATS_WAIT);
      if (const auto st = this->run.state(); st != job_st::live) {
         throw end_error(st, api_kind::text);
      }
      if (!s) {
         throw api_error{503, "the engine didn't answer in time"};
      }
      res.set_content(stats_json(*s, this->run.n_jobs(), this->run.max_jobs()), JSON);
   });
   srv.Get("/v1/models",
           [this](const auto &, auto &res) { res.set_content(model_list(model, t0), JSON); });
   srv.Post("/v1/completions",
            [this](const auto &req, auto &res) { generate(api_kind::text, req, res); });
   srv.Post("/v1/chat/completions",
            [this](const auto &req, auto &res) { generate(api_kind::chat, req, res); });

   if (cfg.port == 0) {
      port = srv.bind_to_any_port(cfg.host);
   }
   else if (srv.bind_to_port(cfg.host, cfg.port)) {
      port = cfg.port;
   }
   if (port < 0) {
      throw std::runtime_error("failed to listen on " + cfg.host + ":" + std::to_string(cfg.port));
   }
   thr = std::thread{[this] { srv.listen_after_bind(); }};
   srv.wait_until_ready();
}

std::vector<token> http_server::impl::prompt(api_kind kind, api_req &req) const {
   std::vector<token> toks;
   if (const auto *txt = std::get_if<std::string>(&req.in)) {
      toks = cdc.encode(*txt);
   }
   else if (const auto *msgs = std::get_if<std::vector<chat_msg>>(&req.in)) {
      toks = cdc.chat(*msgs);
   }
   else {
      toks = std::get<std::vector<token>>(std::move(req.in));
      const auto bad = std::ranges::find_if_not(toks, [&](token t) { return cdc.valid(t); });
      if (bad != toks.end()) {
         throw api_error{400, "token " + std::to_string(*bad) + " isn't in the vocabulary",
                         in_name(kind)};
      }
   }
   if (toks.empty()) {
      throw api_error{400, "the prompt has no tokens", in_name(kind)};
   }
   return toks;
}

void http_server::impl::generate(api_kind kind, const httplib::Request &hreq,
                                 httplib::Response &res) {
   if (!is_json(hreq)) {
      throw api_error{415, "Content-Type must be application/json"};
   }
   auto req = parse_req(kind, hreq.body);
   if (!req.model.empty() && req.model != model) {
      throw api_error{404, "this server only has " + model, "model", "model_not_found"};
   }
   auto toks = prompt(kind, req);
   const size_t n_prompt = toks.size();
   const auto id = (kind == api_kind::text ? "cmpl-" : "chatcmpl-") + std::to_string(t0) + "-" +
                   std::to_string(n_req++);
   api_fmt fmt{kind, req, id, model, now(), req.ids ? toks : std::vector<token>{}};
   const auto out =
      std::make_shared<reply>(cdc, kind, std::move(fmt),
                              run.submit(std::move(toks), req.n_gen, req.ignore_eos), n_prompt);
   out->wait(hreq);
   if (!req.stream) {
      res.set_content(out->whole(hreq), JSON);
      return;
   }
   res.set_header("Cache-Control", "no-cache");
   res.set_chunked_content_provider(
      "text/event-stream", [out](size_t, httplib::DataSink &sink) { return out->pump(sink); });
}

http_server::http_server(runner &run, const codec &cdc, const http_cfg &cfg)
    : p_{std::make_unique<impl>(run, cdc, cfg)} {}

http_server::~http_server() { stop(0ms); }

int http_server::port() const { return p_->port; }

void http_server::stop(std::chrono::milliseconds grace) {
   p_->run.stop();
   const auto end = std::chrono::steady_clock::now() + grace;
   while (p_->run.n_jobs() > 0 && std::chrono::steady_clock::now() < end) {
      std::this_thread::sleep_for(STOP_POLL);
   }
   p_->srv.stop();
   if (p_->thr.joinable()) {
      p_->thr.join();
   }
}

}
