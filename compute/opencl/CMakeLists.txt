cmake_minimum_required(VERSION 3.20)
project(PixelForge_OpenCL LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCL)

# Source files will be added in Phase 2
# if(OpenCL_FOUND)
#     add_library(pixelforge_opencl STATIC src/cl_runner.cpp)
#     target_link_libraries(pixelforge_opencl PUBLIC OpenCL::OpenCL)
# endif()

message(STATUS "PixelForge OpenCL module — Phase 2 implementation pending")
