#include "api.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace ns {

namespace {

using json = nlohmann::ordered_json;

constexpr int64_t MAX_N = std::numeric_limits<int32_t>::max();
constexpr uint32_t N_TEXT = 16;
constexpr uint32_t N_CHAT = 256;

constexpr const char *TEXT_KEYS[] = {
   "model",  "prompt",         "max_tokens", "temperature",      "n",
   "stream", "stream_options", "ignore_eos", "return_token_ids",
};
constexpr const char *CHAT_KEYS[] = {
   "model", "messages", "max_tokens",     "max_completion_tokens", "temperature",
   "n",     "stream",   "stream_options", "ignore_eos",            "return_token_ids",
};
constexpr const char *STREAM_KEYS[] = {"include_usage"};
constexpr const char *MSG_KEYS[] = {"role", "content"};
constexpr const char *ROLES[] = {"system", "user", "assistant", "tool"};

std::string dump(const json &j) { return j.dump(-1, ' ', false, json::error_handler_t::replace); }

[[noreturn]] void fail(const std::string &param, const std::string &why) {
   throw api_error{400, "'" + param + "' " + why, param};
}

const json *get(const json &j, const std::string &key) {
   const auto it = j.find(key);
   return it == j.end() || it->is_null() ? nullptr : &*it;
}

void check_keys(const json &j, std::span<const char *const> keys, const std::string &pre) {
   for (const auto &[key, val] : j.items()) {
      if (!val.is_null() && std::ranges::find(keys, key) == keys.end()) {
         fail(pre + key, "is not supported");
      }
   }
}

std::optional<int64_t> as_int(const json &j, int64_t lo) {
   if (!j.is_number_integer()) {
      return std::nullopt;
   }
   const auto n = j.get<int64_t>();
   return n < lo || n > MAX_N ? std::nullopt : std::optional{n};
}

bool get_bool(const json &j, const std::string &key, const std::string &pre = {}) {
   const auto *v = get(j, key);
   if (!v) {
      return false;
   }
   if (!v->is_boolean()) {
      fail(pre + key, "must be true or false");
   }
   return v->get<bool>();
}

std::optional<uint32_t> get_n(const json &j, const std::string &key) {
   const auto *v = get(j, key);
   if (!v) {
      return std::nullopt;
   }
   const auto n = as_int(*v, 1);
   if (!n) {
      fail(key, "must be a positive integer");
   }
   return static_cast<uint32_t>(*n);
}

uint32_t get_n_gen(api_kind kind, const json &j) {
   const auto n = get_n(j, "max_tokens");
   if (kind == api_kind::text) {
      return n.value_or(N_TEXT);
   }
   const auto m = get_n(j, "max_completion_tokens");
   if (n && m && *n != *m) {
      fail("max_completion_tokens", "must match 'max_tokens' when both are set");
   }
   return m ? *m : n.value_or(N_CHAT);
}

std::variant<std::string, std::vector<token>, std::vector<chat_msg>> get_prompt(const json &j) {
   const auto *v = get(j, "prompt");
   if (v && v->is_string()) {
      return v->get<std::string>();
   }
   if (!v || !v->is_array() || v->empty()) {
      fail("prompt", "must be a string or a non-empty array of token IDs");
   }
   std::vector<token> toks;
   toks.reserve(v->size());
   for (const auto &e : *v) {
      const auto tok = as_int(e, 0);
      if (!tok) {
         fail("prompt", "must be a string or a non-empty array of token IDs");
      }
      toks.push_back(static_cast<token>(*tok));
   }
   return toks;
}

std::vector<chat_msg> get_msgs(const json &j) {
   const auto *v = get(j, "messages");
   if (!v || !v->is_array() || v->empty()) {
      fail("messages", "must be a non-empty array");
   }
   std::vector<chat_msg> msgs;
   for (size_t i = 0; i < v->size(); i++) {
      const auto &m = (*v)[i];
      const auto at = "messages[" + std::to_string(i) + "]";
      if (!m.is_object()) {
         fail(at, "must be an object");
      }
      check_keys(m, MSG_KEYS, at + ".");
      const auto *role = get(m, "role");
      if (!role || !role->is_string() ||
          std::ranges::find(ROLES, role->get<std::string>()) == std::end(ROLES)) {
         fail(at + ".role", "must be system, user, assistant or tool");
      }
      const auto *txt = get(m, "content");
      if (!txt || !txt->is_string()) {
         fail(at + ".content", "must be a string");
      }
      msgs.push_back({role->get<std::string>(), txt->get<std::string>()});
   }
   return msgs;
}

json usage_json(const api_usage &u) {
   return {{"prompt_tokens", u.n_prompt},
           {"completion_tokens", u.n_out},
           {"total_tokens", u.n_prompt + u.n_out},
           {"prompt_tokens_details", {{"cached_tokens", u.n_cached}}}};
}

const char *reason(bool eog) { return eog ? "stop" : "length"; }

const char *chunk_type(api_kind kind) {
   return kind == api_kind::chat ? "chat.completion.chunk" : "text_completion";
}

json wrap(const std::string &id, const char *type, int64_t t, const std::string &model,
          json choices) {
   return {{"id", id},
           {"object", type},
           {"created", t},
           {"model", model},
           {"choices", std::move(choices)}};
}

}

std::string api_error::body() const {
   const auto opt = [](const std::string &s) { return s.empty() ? json(nullptr) : json(s); };
   const char *type = status < 500 ? "invalid_request_error" : "server_error";
   return dump({{"error",
                 {{"message", what()},
                  {"type", type},
                  {"param", opt(param)},
                  {"code", opt(code)}}}});
}

api_req parse_req(api_kind kind, std::string_view body) {
   const auto j = json::parse(body, nullptr, false);
   if (j.is_discarded()) {
      throw api_error{400, "the request body is not valid JSON"};
   }
   if (!j.is_object()) {
      throw api_error{400, "the request body must be a JSON object"};
   }
   const bool chat = kind == api_kind::chat;
   check_keys(j, chat ? std::span<const char *const>{CHAT_KEYS} : TEXT_KEYS, "");

   api_req r;
   if (const auto *v = get(j, "model")) {
      if (!v->is_string()) {
         fail("model", "must be a string");
      }
      r.model = v->get<std::string>();
   }
   if (const auto *v = get(j, "temperature"); v && (!v->is_number() || v->get<double>() != 0)) {
      fail("temperature", "must be 0, because only greedy sampling is supported");
   }
   if (const auto n = get_n(j, "n"); n && *n != 1) {
      fail("n", "must be 1");
   }
   r.n_gen = get_n_gen(kind, j);
   r.stream = get_bool(j, "stream");
   r.ignore_eos = get_bool(j, "ignore_eos");
   r.ids = get_bool(j, "return_token_ids");
   if (const auto *v = get(j, "stream_options")) {
      if (!r.stream || !v->is_object()) {
         fail("stream_options", "must be an object, and needs 'stream' to be true");
      }
      check_keys(*v, STREAM_KEYS, "stream_options.");
      r.usage = get_bool(*v, "include_usage", "stream_options.");
   }
   if (chat) {
      r.in = get_msgs(j);
   }
   else {
      r.in = get_prompt(j);
   }
   return r;
}

api_fmt::api_fmt(api_kind kind, const api_req &req, std::string id, std::string model, int64_t t,
                 std::vector<token> prompt)
    : kind_{kind}, usage_{req.usage}, ids_{req.ids}, id_{std::move(id)},
      model_{std::move(model)}, t_{t}, prompt_{std::move(prompt)} {}

std::string api_fmt::piece(std::string_view txt, token tok) {
   const bool first = std::exchange(first_, false);
   return chunk(txt, {tok}, first, nullptr);
}

std::string api_fmt::finish(std::string_view txt, bool eog, const api_usage &u) const {
   auto out = chunk(txt, {}, false, reason(eog));
   if (usage_) {
      auto j = wrap(id_, chunk_type(kind_), t_, model_, json::array());
      j["usage"] = usage_json(u);
      out += sse(dump(j));
   }
   return out + sse("[DONE]");
}

std::string api_fmt::whole(std::string_view txt, const std::vector<token> &toks, bool eog,
                           const api_usage &u) const {
   const bool chat = kind_ == api_kind::chat;
   json c{{"index", 0}};
   if (chat) {
      c["message"] = {{"role", "assistant"}, {"content", txt}};
   }
   else {
      c["text"] = txt;
   }
   c["logprobs"] = nullptr;
   c["finish_reason"] = reason(eog);
   if (ids_) {
      c["token_ids"] = toks;
   }
   auto j = wrap(id_, chat ? "chat.completion" : "text_completion", t_, model_, json::array({c}));
   if (ids_) {
      j["prompt_token_ids"] = prompt_;
   }
   j["usage"] = usage_json(u);
   return dump(j);
}

std::string api_fmt::chunk(std::string_view txt, const std::vector<token> &toks, bool first,
                           const char *why) const {
   json c{{"index", 0}};
   if (kind_ == api_kind::chat) {
      c["delta"] = json::object();
      if (first) {
         c["delta"]["role"] = "assistant";
      }
      if (!why || !txt.empty()) {
         c["delta"]["content"] = txt;
      }
   }
   else {
      c["text"] = txt;
   }
   c["logprobs"] = nullptr;
   c["finish_reason"] = why ? json(why) : json(nullptr);
   if (ids_) {
      c["token_ids"] = toks;
   }
   auto j = wrap(id_, chunk_type(kind_), t_, model_, json::array({c}));
   if (ids_ && first) {
      j["prompt_token_ids"] = prompt_;
   }
   if (usage_) {
      j["usage"] = nullptr;
   }
   return sse(dump(j));
}

std::string sse(std::string_view data) { return "data: " + std::string{data} + "\n\n"; }

std::string model_list(std::string_view model, int64_t t) {
   const json m{
      {"id", model}, {"object", "model"}, {"created", t}, {"owned_by", "nanosanctum"}};
   return dump({{"object", "list"}, {"data", json::array({m})}});
}

std::string stats_json(const gen_stats &s, size_t n_jobs, size_t max_jobs) {
   return dump({{"cells", s.n_cells},
                {"used", s.n_used},
                {"reserved", s.n_committed},
                {"idle", s.n_idle},
                {"shared", s.n_shared},
                {"active", s.n_active},
                {"waiting", s.n_waiting},
                {"nodes", s.n_nodes},
                {"hit", s.cache.n_hit},
                {"skip", s.cache.n_skip},
                {"dedup", s.cache.n_dedup},
                {"evict", s.cache.n_evict},
                {"jobs", n_jobs},
                {"max_jobs", max_jobs}});
}

}
