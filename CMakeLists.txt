cmake_minimum_required(VERSION 3.22)
project(nanosanctum LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
   set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries" FORCE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/CMakeLists.txt")
   message(FATAL_ERROR "Missing llama.cpp: run git submodule update --init")
endif()

add_subdirectory(third_party/llama.cpp EXCLUDE_FROM_ALL)

add_library(ns_opts INTERFACE)
target_compile_features(ns_opts INTERFACE cxx_std_20)
target_compile_options(ns_opts INTERFACE -Wall -Wextra -Wpedantic)

find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_library(ns_core STATIC src/budget.cpp src/kv_ledger.cpp src/prefix_cache.cpp
   src/runner.cpp src/scheduler.cpp src/server_opts.cpp src/usage.cpp src/utf8.cpp)
target_include_directories(ns_core PUBLIC src)
target_link_libraries(ns_core PUBLIC ns_opts Threads::Threads)

add_library(ns_json INTERFACE)
target_include_directories(ns_json SYSTEM INTERFACE
   "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/vendor")

add_library(ns_api STATIC src/api.cpp)
target_link_libraries(ns_api PUBLIC ns_core PRIVATE ns_json)

add_library(ns_httplib STATIC third_party/llama.cpp/vendor/cpp-httplib/httplib.cpp)
target_compile_features(ns_httplib PRIVATE cxx_std_20)
target_compile_options(ns_httplib PRIVATE -w)
target_link_libraries(ns_httplib PUBLIC ns_json Threads::Threads)

add_library(ns_http STATIC src/http.cpp src/serve.cpp)
target_link_libraries(ns_http PUBLIC ns_core PRIVATE ns_api ns_httplib)

add_library(ns_llama STATIC src/llama_util.cpp)
target_include_directories(ns_llama PUBLIC src)
target_link_libraries(ns_llama PUBLIC ns_opts llama)

add_library(ns_engine STATIC src/engine.cpp src/chat.cpp src/agent.cpp
   src/startup.cpp)
target_link_libraries(ns_engine PUBLIC ns_core ns_llama)

add_executable(ns_smoke src/smoke.cpp)
target_link_libraries(ns_smoke PRIVATE ns_llama)

add_executable(ns_bench src/bench.cpp)
target_link_libraries(ns_bench PRIVATE ns_engine)

add_executable(ns_server src/server.cpp)
target_link_libraries(ns_server PRIVATE ns_engine ns_http)

enable_testing()
foreach(t budget kv_ledger prefix_cache runner scheduler server_opts usage utf8)
   add_executable(test_${t} tests/test_${t}.cpp)
   target_link_libraries(test_${t} PRIVATE ns_core)
   add_test(NAME ${t} COMMAND test_${t})
endforeach()
set_tests_properties(runner PROPERTIES TIMEOUT 60)

add_executable(test_api tests/test_api.cpp)
target_link_libraries(test_api PRIVATE ns_api ns_json)
add_test(NAME api COMMAND test_api)

foreach(t http serve)
   add_executable(test_${t} tests/test_${t}.cpp)
   target_link_libraries(test_${t} PRIVATE ns_http ns_httplib ns_json)
   add_test(NAME ${t} COMMAND test_${t})
   set_tests_properties(${t} PROPERTIES TIMEOUT 120 LABELS port)
endforeach()

add_test(NAME stream
   COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_stream.py")
set_tests_properties(stream PROPERTIES TIMEOUT 120 LABELS port)

add_test(NAME tools
   COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tools.py")
set_tests_properties(tools PROPERTIES TIMEOUT 120)
add_test(NAME agents
   COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_agents.py")
set_tests_properties(agents PROPERTIES TIMEOUT 120 LABELS port)
add_test(NAME trace
   COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_trace.py")
set_tests_properties(trace PROPERTIES TIMEOUT 60)
add_test(NAME record
   COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_record.py")
set_tests_properties(record PROPERTIES TIMEOUT 180 LABELS port)
add_test(NAME demo
   COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_demo.py")
set_tests_properties(demo PROPERTIES TIMEOUT 120 LABELS port)

set(NS_MODEL "${CMAKE_CURRENT_SOURCE_DIR}/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
   CACHE FILEPATH "Model used by the model-backed tests")
set(NS_VOCAB "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/models/ggml-vocab-gpt-2.gguf")
add_executable(test_chat tests/test_chat.cpp)
target_link_libraries(test_chat PRIVATE ns_engine)
add_test(NAME chat COMMAND test_chat ${NS_MODEL} ${NS_VOCAB})
set_tests_properties(chat PROPERTIES SKIP_RETURN_CODE 77)

foreach(t kv_real engine agent)
   add_executable(test_${t} tests/test_${t}.cpp)
   target_link_libraries(test_${t} PRIVATE ns_engine)
   add_test(NAME ${t} COMMAND test_${t} ${NS_MODEL})
   set_tests_properties(${t} PROPERTIES SKIP_RETURN_CODE 77 LABELS model)
endforeach()
