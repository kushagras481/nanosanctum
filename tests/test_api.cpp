#include "api.h"
#include "check.h"

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>
#include <vector>

namespace {

using json = nlohmann::json;
using ns::api_kind;
using toks = std::vector<ns::token>;
using msgs = std::vector<ns::chat_msg>;

constexpr auto TEXT = api_kind::text;
constexpr auto CHAT = api_kind::chat;

std::string text(const std::string &more) { return R"({"prompt":"hi")" + more + "}"; }

std::string chat(const std::string &more) {
   return R"({"messages":[{"role":"user","content":"hi"}])" + more + "}";
}

void bad(api_kind kind, const std::string &body, const std::string &param,
         std::string_view why = {}) {
   try {
      ns::parse_req(kind, body);
   }
   catch (const ns::api_error &e) {
      const auto j = json::parse(e.body());
      CHECK(e.status == 400 && e.param == param);
      CHECK(j.size() == 1 && j["error"].size() == 4);
      const std::string_view msg{e.what()};
      CHECK(j["error"]["message"] == msg && !msg.empty() && msg.find(why) != msg.npos);
      CHECK(j["error"]["type"] == "invalid_request_error" && j["error"]["code"].is_null());
      CHECK(param.empty() ? j["error"]["param"].is_null() : j["error"]["param"] == param);
      return;
   }
   CHECK(false);
}

void both_bad(const std::string &more, const std::string &param) {
   bad(TEXT, text(more), param);
   bad(CHAT, chat(more), param);
}

void test_defaults() {
   const auto t = ns::parse_req(TEXT, text(""));
   CHECK(std::get<std::string>(t.in) == "hi" && t.n_gen == 16 && t.model.empty());
   CHECK(!t.stream && !t.usage && !t.ignore_eos && !t.ids);
   const auto c = ns::parse_req(CHAT, chat(""));
   CHECK(std::get<msgs>(c.in) == (msgs{{"user", "hi"}}) && c.n_gen == 256 && c.model.empty());
   CHECK(!c.stream && !c.usage && !c.ignore_eos && !c.ids);
}

void test_fields() {
   const std::string more =
      R"(,"model":"m","max_tokens":7,"temperature":0.0,"n":1,"stream":true,)"
      R"("stream_options":{"include_usage":true},"ignore_eos":true,"return_token_ids":true)";
   for (const auto &r : {ns::parse_req(TEXT, text(more)), ns::parse_req(CHAT, chat(more))}) {
      CHECK(r.model == "m" && r.n_gen == 7 && r.stream && r.usage && r.ignore_eos && r.ids);
   }
   const std::string nulls =
      R"(,"model":null,"max_tokens":null,"temperature":null,"n":null,"stream":null,)"
      R"("stream_options":null,"ignore_eos":null,"return_token_ids":null,"stop":null)";
   CHECK(ns::parse_req(TEXT, text(nulls)).n_gen == 16);
   CHECK(ns::parse_req(CHAT, chat(nulls)).n_gen == 256);
   const auto off = ns::parse_req(TEXT, text(R"(,"stream":true,"stream_options":{})"));
   CHECK(off.stream && !off.usage);
   CHECK(ns::parse_req(CHAT, chat(R"(,"max_completion_tokens":9)")).n_gen == 9);
   CHECK(ns::parse_req(CHAT, chat(R"(,"max_tokens":9,"max_completion_tokens":9)")).n_gen == 9);
   CHECK(ns::parse_req(TEXT, text(R"(,"max_tokens":2147483647)")).n_gen == 2147483647);
}

void test_prompts() {
   CHECK(std::get<toks>(ns::parse_req(TEXT, R"({"prompt":[0,5,2147483647]})").in) ==
         (toks{0, 5, 2147483647}));
   CHECK(std::get<std::string>(ns::parse_req(TEXT, R"({"prompt":""})").in).empty());
   CHECK(std::get<std::string>(ns::parse_req(TEXT, R"({"prompt":"a\u0000€"})").in) ==
         std::string("a\0\xE2\x82\xAC", 5));
   for (const char *p : {"null", "5", "true", "{}", "[]", "[-1]", "[1.0]", "[1,true]", "[\"a\"]",
                         "[[1]]", "[2147483648]", "[4294967296]", "[18446744073709551615]",
                         "[18446744073709551616]", "[-9223372036854775808]"}) {
      bad(TEXT, std::string{R"({"prompt":)"} + p + "}", "prompt");
   }
   bad(TEXT, "{}", "prompt");

   const auto r = ns::parse_req(CHAT, R"({"messages":[{"role":"system","content":"s"},)"
                                      R"({"role":"user","content":""},)"
                                      R"({"role":"assistant","content":"a"},)"
                                      R"({"role":"tool","content":"t"}]})");
   CHECK(std::get<msgs>(r.in) ==
         (msgs{{"system", "s"}, {"user", ""}, {"assistant", "a"}, {"tool", "t"}}));
   for (const char *m : {"null", "\"hi\"", "{}", "[]"}) {
      bad(CHAT, std::string{R"({"messages":)"} + m + "}", "messages");
   }
   bad(CHAT, "{}", "messages");
   const struct {
      const char *msg;
      const char *param;
   } cases[] = {
      {"5", "messages[1]"},
      {R"({"content":"a"})", "messages[1].role"},
      {R"({"role":"ipython","content":"a"})", "messages[1].role"},
      {R"({"role":"function","content":"a"})", "messages[1].role"},
      {R"({"role":"Tool","content":"a"})", "messages[1].role"},
      {R"({"role":"tool","content":"a","tool_call_id":"b"})", "messages[1].tool_call_id"},
      {R"({"role":1,"content":"a"})", "messages[1].role"},
      {R"({"role":"user"})", "messages[1].content"},
      {R"({"role":"user","content":[{"type":"text","text":"a"}]})", "messages[1].content"},
      {R"({"role":"user","content":"a","name":"b"})", "messages[1].name"},
   };
   for (const auto &c : cases) {
      bad(CHAT, std::string{R"({"messages":[{"role":"user","content":"a"},)"} + c.msg + "]}",
          c.param);
   }
}

void test_rejects() {
   for (const auto kind : {TEXT, CHAT}) {
      for (const char *b : {"", "{", "nope", "{\"prompt\":\"\xFF\"}", "{} {}"}) {
         bad(kind, b, "", "valid JSON");
      }
      for (const char *b : {"null", "[]", "\"a\"", "1"}) {
         bad(kind, b, "", "JSON object");
      }
      bad(kind, std::string(200000, '['), "", "valid JSON");
   }
   bad(TEXT, text(R"(,"messages":[])"), "messages");
   bad(TEXT, text(R"(,"max_completion_tokens":5)"), "max_completion_tokens");
   bad(CHAT, chat(R"(,"prompt":"hi")"), "prompt");
   bad(CHAT, chat(R"(,"max_tokens":8,"max_completion_tokens":9)"), "max_completion_tokens");
   bad(CHAT, chat(R"(,"max_completion_tokens":0)"), "max_completion_tokens");
   for (const char *k : {"stop", "logprobs", "tools", "top_p", "seed", "user", "what"}) {
      both_bad(std::string{",\""} + k + "\":1", k);
   }
   both_bad(R"(,"stop":false)", "stop");
   both_bad(R"(,"model":5)", "model");
   for (const char *v : {"0.7", "1", "-1", "\"0\"", "false"}) {
      both_bad(std::string{",\"temperature\":"} + v, "temperature");
   }
   for (const char *v : {"0", "2", "1.0", "\"1\"", "true"}) {
      both_bad(std::string{",\"n\":"} + v, "n");
   }
   for (const char *v : {"0", "-1", "1.5", "1e3", "\"5\"", "true", "2147483648", "4294967297",
                         "18446744073709551615"}) {
      both_bad(std::string{",\"max_tokens\":"} + v, "max_tokens");
   }
   for (const char *k : {"stream", "ignore_eos", "return_token_ids"}) {
      both_bad(std::string{",\""} + k + "\":1", k);
      both_bad(std::string{",\""} + k + "\":\"true\"", k);
   }
   both_bad(R"(,"stream_options":{"include_usage":true})", "stream_options");
   both_bad(R"(,"stream":false,"stream_options":{})", "stream_options");
   both_bad(R"(,"stream":true,"stream_options":true)", "stream_options");
   both_bad(R"(,"stream":true,"stream_options":{"include_usage":1})",
            "stream_options.include_usage");
   both_bad(R"(,"stream":true,"stream_options":{"other":1})", "stream_options.other");
}

void test_errors() {
   const ns::api_error full{503, "too many requests", "", "busy"};
   CHECK(json::parse(full.body()) ==
         json::parse(R"({"error":{"message":"too many requests","type":"server_error",)"
                     R"("param":null,"code":"busy"}})"));
   const ns::api_error raw{400, "bad \xFF", "p\"", "c"};
   CHECK(json::parse(raw.body())["error"]["message"] == "bad \xEF\xBF\xBD");
   CHECK(json::parse(raw.body())["error"]["param"] == "p\"");
}

std::vector<json> events(std::string_view s) {
   std::vector<json> out;
   while (!s.empty()) {
      const auto end = s.find("\n\n");
      CHECK(end != std::string_view::npos && s.starts_with("data: "));
      const auto data = s.substr(6, end - 6);
      CHECK(data.find('\n') == std::string_view::npos);
      out.push_back(data == "[DONE]" ? json("[DONE]") : json::parse(data));
      s.remove_prefix(end + 2);
   }
   return out;
}

json base(const char *type, json choice) {
   return {{"id", "x-1"},
           {"object", type},
           {"created", 9},
           {"model", "m"},
           {"choices", json::array({std::move(choice)})}};
}

void test_stream() {
   const json usage = json::parse(R"({"prompt_tokens":10,"completion_tokens":3,)"
                                  R"("total_tokens":13,)"
                                  R"("prompt_tokens_details":{"cached_tokens":4}})");
   for (const auto kind : {TEXT, CHAT}) {
      for (const bool ids : {false, true}) {
         for (const bool use : {false, true}) {
            ns::api_req r;
            r.ids = ids;
            r.usage = use;
            ns::api_fmt f{kind, r, "x-1", "m", 9, {3, 1, 4}};
            const auto got = events(f.piece("", 5) + f.piece("a\n\n\"", 6) +
                                    f.finish("", true, {10, 3, 4}));
            const bool c = kind == CHAT;
            std::vector<json> want;
            const auto add = [&](json part, const json &why, const json &tok) {
               json ch{{"index", 0}, {"logprobs", nullptr}, {"finish_reason", why}};
               ch[c ? "delta" : "text"] = std::move(part);
               if (ids) {
                  ch["token_ids"] = tok;
               }
               auto j = base(c ? "chat.completion.chunk" : "text_completion", ch);
               if (ids && want.empty()) {
                  j["prompt_token_ids"] = json::array({3, 1, 4});
               }
               if (use) {
                  j["usage"] = nullptr;
               }
               want.push_back(j);
            };
            add(c ? json::parse(R"({"role":"assistant","content":""})") : json(""), nullptr,
                json::array({5}));
            add(c ? json::parse(R"({"content":"a\n\n\""})") : json("a\n\n\""), nullptr,
                json::array({6}));
            add(c ? json::object() : json(""), "stop", json::array());
            if (use) {
               auto j = base(c ? "chat.completion.chunk" : "text_completion", nullptr);
               j["choices"] = json::array();
               j["usage"] = usage;
               want.push_back(j);
            }
            want.push_back("[DONE]");
            CHECK(got == want);

            const auto last = events(f.finish("\xEF\xBF\xBD", false, {}));
            const auto &ch = last.at(0)["choices"][0];
            CHECK(ch["finish_reason"] == "length");
            CHECK((c ? ch["delta"]["content"] : ch["text"]) == "\xEF\xBF\xBD");
         }
      }
   }
}

void test_whole() {
   for (const bool ids : {false, true}) {
      ns::api_req r;
      r.ids = ids;
      json t{{"index", 0}, {"text", "ab"}, {"logprobs", nullptr}, {"finish_reason", "length"}};
      json c{{"index", 0}, {"logprobs", nullptr}, {"finish_reason", "stop"}};
      c["message"] = json::parse(R"({"role":"assistant","content":"ab"})");
      if (ids) {
         t["token_ids"] = c["token_ids"] = json::parse("[7,8]");
      }
      auto want_t = base("text_completion", t);
      auto want_c = base("chat.completion", c);
      if (ids) {
         want_t["prompt_token_ids"] = json::array({3, 1, 4});
         want_c["prompt_token_ids"] = json::array({2, 7});
      }
      want_t["usage"] = want_c["usage"] =
         json::parse(R"({"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,)"
                     R"("prompt_tokens_details":{"cached_tokens":4}})");
      const ns::api_fmt ft{TEXT, r, "x-1", "m", 9, {3, 1, 4}};
      const ns::api_fmt fc{CHAT, r, "x-1", "m", 9, {2, 7}};
      CHECK(json::parse(ft.whole("ab", {7, 8}, false, {10, 2, 4})) == want_t);
      CHECK(json::parse(fc.whole("ab", {7, 8}, true, {10, 2, 4})) == want_c);
   }
   CHECK(json::parse(ns::model_list("m", 9)) ==
         json::parse(R"({"object":"list","data":[{"id":"m","object":"model","created":9,)"
                     R"("owned_by":"nanosanctum"}]})"));
}

}

int main() {
   test_defaults();
   test_fields();
   test_prompts();
   test_rejects();
   test_errors();
   test_stream();
   test_whole();
   return 0;
}
