find_package(Git QUIET)
set(PLACV_BENCH_REVISION "unknown")
if(GIT_FOUND)
    execute_process(COMMAND "${GIT_EXECUTABLE}" describe --always --dirty --abbrev=12
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" OUTPUT_VARIABLE PLACV_BENCH_REVISION
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE placv_git_status)
    if(NOT placv_git_status EQUAL 0)
        set(PLACV_BENCH_REVISION "unknown")
    endif()
endif()
# git describe --dirty does not include new, untracked benchmark/test sources.
if(GIT_FOUND AND NOT PLACV_BENCH_REVISION STREQUAL "unknown")
    execute_process(COMMAND "${GIT_EXECUTABLE}" status --porcelain --untracked-files=normal
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}" OUTPUT_VARIABLE placv_git_changes
        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE placv_git_status)
    if(placv_git_status EQUAL 0 AND NOT placv_git_changes STREQUAL "" AND
       NOT PLACV_BENCH_REVISION MATCHES "-dirty$")
        string(APPEND PLACV_BENCH_REVISION "-dirty")
    endif()
endif()
configure_file(build_info.h.in "${CMAKE_CURRENT_BINARY_DIR}/build_info.in" @ONLY)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/generated/$<CONFIG>/placv_benchmark_info.h"
    INPUT "${CMAKE_CURRENT_BINARY_DIR}/build_info.in")
add_executable(placv_benchmark image_pipeline.cpp)
target_include_directories(placv_benchmark PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/generated/$<CONFIG>")
target_link_libraries(placv_benchmark PRIVATE placv::placv)
set_target_properties(placv_benchmark PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(placv_benchmark PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(placv_benchmark PRIVATE -Wall -Wextra -Wpedantic)
endif()
if(PLACV_BUILD_TESTS)
    add_test(NAME placv.benchmark_cli
        COMMAND "${CMAKE_COMMAND}" "-DBENCHMARK=$<TARGET_FILE:placv_benchmark>"
            "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/data/cli" -P "${PROJECT_SOURCE_DIR}/tests/check_benchmark.cmake")
    set_tests_properties(placv.benchmark_cli PROPERTIES TIMEOUT 60)
endif()
