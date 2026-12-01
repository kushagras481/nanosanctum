#pragma once

#include "codec.h"
#include "runner.h"

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>

namespace ns {

struct http_cfg {
   std::string model;
   std::string host = "127.0.0.1";
   int port = 8080;
   size_t max_body = 1 << 20;
};

class http_server {
public:
   http_server(runner &run, const codec &cdc, const http_cfg &cfg);
   ~http_server();
   http_server(const http_server &) = delete;
   http_server &operator=(const http_server &) = delete;

   int port() const;
   void stop(std::chrono::milliseconds grace);

private:
   struct impl;
   std::unique_ptr<impl> p_;
};

}
