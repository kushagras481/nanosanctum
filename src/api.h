#pragma once

#include "codec.h"
#include "gen.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace ns {

enum class api_kind { text, chat };

struct api_req {
   std::variant<std::string, std::vector<token>, std::vector<chat_msg>> in;
   std::string model;
   uint32_t n_gen = 0;
   bool stream = false;
   bool usage = false;
   bool ignore_eos = false;
   bool ids = false;
};

struct api_error : std::runtime_error {
   api_error(int status, const std::string &msg, std::string param = {}, std::string code = {})
       : std::runtime_error{msg}, status{status}, param{std::move(param)}, code{std::move(code)} {}

   std::string body() const;

   int status;
   std::string param;
   std::string code;
};

struct api_usage {
   size_t n_prompt = 0;
   size_t n_out = 0;
   size_t n_cached = 0;
};

api_req parse_req(api_kind kind, std::string_view body);

class api_fmt {
public:
   api_fmt(api_kind kind, const api_req &req, std::string id, std::string model, int64_t t,
           std::vector<token> prompt);

   std::string piece(std::string_view txt, token tok);
   std::string finish(std::string_view txt, bool eog, const api_usage &u) const;
   std::string whole(std::string_view txt, const std::vector<token> &toks, bool eog,
                     const api_usage &u) const;

private:
   std::string chunk(std::string_view txt, const std::vector<token> &toks, bool first,
                     const char *why) const;

   api_kind kind_;
   bool usage_;
   bool ids_;
   bool first_ = true;
   std::string id_;
   std::string model_;
   int64_t t_;
   std::vector<token> prompt_;
};

std::string sse(std::string_view data);
std::string model_list(std::string_view model, int64_t t);
std::string stats_json(const gen_stats &s, size_t n_jobs, size_t max_jobs);

}
