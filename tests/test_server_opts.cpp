#include "check.h"
#include "server_opts.h"

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <vector>

namespace {

std::optional<ns::server_opts> parse(std::initializer_list<const char *> args) {
   const std::vector<const char *> v{args};
   return ns::parse_server_opts(v);
}

void test_defaults() {
   const auto o = parse({"m.gguf"});
   CHECK(o);
   CHECK(o->model == "m.gguf");
   CHECK(o->port == 8080);
   CHECK(o->n_ctx == 16384);
   CHECK(o->n_slots == 4);
   CHECK(o->n_batch == 512);
   CHECK(o->n_prefill == 256);
   CHECK(o->n_hold == 128);
   CHECK(o->max_jobs == 16);
   CHECK(o->limit_mb == 0);
   CHECK(o->reserve_mb == 0);
   CHECK(o->join);
}

void test_all() {
   const auto o = parse({"m.gguf", "--no-join", "--ctx", "1", "--slots", "2", "--batch", "3",
                         "--prefill", "4", "--hold", "5", "--jobs", "6", "--limit-mb", "7",
                         "--reserve-mb", "8", "--port", "9"});
   CHECK(o);
   CHECK(o->model == "m.gguf");
   CHECK(o->n_ctx == 1);
   CHECK(o->n_slots == 2);
   CHECK(o->n_batch == 3);
   CHECK(o->n_prefill == 4);
   CHECK(o->n_hold == 5);
   CHECK(o->max_jobs == 6);
   CHECK(o->limit_mb == 7);
   CHECK(o->reserve_mb == 8);
   CHECK(o->port == 9);
   CHECK(!o->join);
}

void test_limits() {
   CHECK(parse({"m", "--port", "0"})->port == 0);
   CHECK(parse({"m", "--port", "65535"})->port == 65535);
   CHECK(!parse({"m", "--port", "65536"}));
   CHECK(parse({"m", "--hold", "0"})->n_hold == 0);
   for (const char *name : {"--ctx", "--slots", "--batch", "--prefill", "--jobs"}) {
      CHECK(parse({"m", name, "1"}));
      CHECK(!parse({"m", name, "0"}));
   }
   CHECK(parse({"m", "--ctx", "1", "--ctx", "2"})->n_ctx == 2);
   CHECK(parse({"m", "--ctx", "4294967295"})->n_ctx == UINT32_MAX);
   CHECK(!parse({"m", "--ctx", "4294967296"}));
}

void test_budget() {
   const auto o = parse({"m", "--reserve-mb", "0", "--limit-mb", "1"});
   CHECK(o);
   CHECK(o->limit_mb == 1);
   CHECK(o->reserve_mb == 0);
   CHECK(!parse({"m", "--limit-mb", "0", "--reserve-mb", "1"}));
   CHECK(!parse({"m", "--limit-mb", "1"}));
   CHECK(!parse({"m", "--reserve-mb", "1"}));
   CHECK(!parse({"m", "--reserve-mb", "0"}));
}

void test_bad() {
   CHECK(!parse({}));
   CHECK(!parse({"--ctx", "1"}));
   CHECK(!parse({"--no-join"}));
   CHECK(!parse({"m", "n"}));
   CHECK(!parse({"m", "--nope", "1"}));
   CHECK(!parse({"m", "--ctx"}));
   CHECK(!parse({"m", "--no-join", "1"}));
   CHECK(!parse({"m", "--no-join", "--port"}));
   for (const char *val : {"", "-1", "+1", " 1", "1 ", "1k", "0x10", "--no-join"}) {
      CHECK(!parse({"m", "--ctx", val}));
   }
}

}

int main() {
   test_defaults();
   test_all();
   test_limits();
   test_budget();
   test_bad();
   return 0;
}
