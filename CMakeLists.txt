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

add_executable(ns_smoke src/smoke.cpp)
target_compile_features(ns_smoke PRIVATE cxx_std_20)
target_compile_options(ns_smoke PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(ns_smoke PRIVATE llama)
