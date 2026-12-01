#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace ns {

struct server_opts {
   std::string model;
   uint32_t port = 8080;
   uint32_t n_ctx = 16384;
   uint32_t n_slots = 4;
   uint32_t n_batch = 512;
   uint32_t n_prefill = 256;
   uint32_t n_hold = 128;
   uint32_t max_jobs = 16;
   uint32_t limit_mb = 0;
   uint32_t reserve_mb = 0;
   bool join = true;
};

constexpr const char *SERVER_ARGS =
   "<model.gguf> [--port N] [--ctx N] [--slots N] [--batch N] [--prefill N] [--hold N] "
   "[--jobs N] [--limit-mb N --reserve-mb N] [--no-join]";

std::optional<server_opts> parse_server_opts(std::span<const char *const> args);

}
