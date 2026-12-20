cmake_minimum_required(VERSION 3.25)
project(PlaMatchPlaCVInterop LANGUAGES CXX)

# Standalone installed-package test. PlaCV is not a PlaMatch build dependency.
find_package(plamatrix CONFIG REQUIRED)
find_package(PlaCV CONFIG REQUIRED)
find_package(PlaMatch CONFIG REQUIRED)
add_executable(resident_images resident_images.cpp)
target_compile_features(resident_images PRIVATE cxx_std_20)
target_link_libraries(resident_images PRIVATE placv::placv PlaMatch::plamatch plamatrix::plamatrix)
enable_testing()
add_test(NAME PlaCVToPlaMatchCuda COMMAND resident_images)
