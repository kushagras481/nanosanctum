#pragma once

#include "check.h"
#include "fake_gen.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <thread>

template <class F> void until(F f) {
   const auto end = std::chrono::steady_clock::now() + LONG;
   while (!f()) {
      CHECK(std::chrono::steady_clock::now() < end);
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
   }
}

inline nlohmann::json req(ns::token tok, uint32_t n_gen, bool stream = false) {
   return {{"prompt", {tok}},    {"max_tokens", n_gen},         {"stream", stream},
           {"ignore_eos", true}, {"return_token_ids", true}};
}

class raw {
public:
   explicit raw(int port) : fd_{socket(AF_INET, SOCK_STREAM, 0)} {
      CHECK(fd_ >= 0);
      const timeval tv{LONG.count(), 0};
      CHECK(setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv) == 0);
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(static_cast<uint16_t>(port));
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      CHECK(connect(fd_, reinterpret_cast<const sockaddr *>(&addr), sizeof addr) == 0);
   }
   ~raw() { close(fd_); }
   raw(const raw &) = delete;
   raw &operator=(const raw &) = delete;

   void post(const char *path, const nlohmann::json &body) {
      const auto txt = body.dump();
      const auto msg = "POST " + std::string{path} +
                       " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                       "Content-Length: " +
                       std::to_string(txt.size()) + "\r\n\r\n" + txt;
      send_all(msg);
   }

   void get(const char *path) {
      send_all("GET " + std::string{path} + " HTTP/1.1\r\nHost: localhost\r\n\r\n");
   }

   void end_send() { CHECK(shutdown(fd_, SHUT_WR) == 0); }

   const std::string &read_until(std::string_view s) {
      size_t from = 0;
      while (buf_.find(s, from) == std::string::npos) {
         from = buf_.size() - std::min(buf_.size(), s.size());
         CHECK(more());
      }
      return buf_;
   }

   const std::string &read_all() {
      while (more()) {
      }
      return buf_;
   }

private:
   void send_all(const std::string &msg) {
      CHECK(send(fd_, msg.data(), msg.size(), 0) == static_cast<ssize_t>(msg.size()));
   }

   bool more() {
      char tmp[4096];
      const auto n = recv(fd_, tmp, sizeof tmp, 0);
      CHECK(n >= 0);
      buf_.append(tmp, static_cast<size_t>(n));
      return n > 0;
   }

   int fd_;
   std::string buf_;
};

inline bool has(std::string_view s, std::string_view part) { return s.find(part) != s.npos; }
