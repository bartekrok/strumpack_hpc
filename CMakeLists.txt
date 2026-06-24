cmake_minimum_required(VERSION 3.14)
project(StrumpackSolverExample CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(STRUMPACK REQUIRED)

add_executable(solver main.cpp)

target_link_libraries(solver PRIVATE STRUMPACK::strumpack)