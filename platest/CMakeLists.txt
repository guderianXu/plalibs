cmake_minimum_required(VERSION 3.16)
project(platest VERSION 0.3.0 LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(cmake/platestDiscoverTests.cmake)
option(PLATEST_BUILD_TESTS "Build platest's own tests (requires C++11)" OFF)
option(PLATEST_BUILD_CTEST_REPORT "Build and install the CTest HTML report tool (requires C++11)" OFF)
option(PLATEST_BUILD_EXAMPLES "Build C and C++ examples" OFF)
option(PLATEST_BUILD_BENCHMARK "Build the optional C++11 benchmark runner" OFF)

add_library(platest STATIC src/platest.c)
add_library(platest::platest ALIAS platest)
target_compile_features(platest PUBLIC c_std_99)
set_target_properties(platest PROPERTIES C_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_include_directories(platest PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

add_library(platest_main STATIC src/main.c)
add_library(platest::main ALIAS platest_main)
set_target_properties(platest_main PROPERTIES EXPORT_NAME main)
target_link_libraries(platest_main PUBLIC platest)
if(WIN32)
    target_link_libraries(platest_main PRIVATE shell32)
endif()

if(PLATEST_BUILD_TESTS OR PLATEST_BUILD_EXAMPLES OR PLATEST_BUILD_CTEST_REPORT OR PLATEST_BUILD_BENCHMARK)
    enable_language(CXX)
endif()
if(PLATEST_BUILD_BENCHMARK OR PLATEST_BUILD_TESTS OR PLATEST_BUILD_EXAMPLES)
    add_library(platest_benchmark STATIC src/benchmark.cpp)
    add_library(platest::benchmark ALIAS platest_benchmark)
    target_link_libraries(platest_benchmark PUBLIC platest::platest)
    target_compile_features(platest_benchmark PUBLIC cxx_std_11)
    target_compile_definitions(platest_benchmark PRIVATE
        "PLATEST_BENCHMARK_BUILD_CONFIG=\"$<CONFIG>\""
        "PLATEST_BENCHMARK_COMPILER=\"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\""
        "PLATEST_BENCHMARK_TARGET_SYSTEM=\"${CMAKE_SYSTEM_NAME}\""
        "PLATEST_BENCHMARK_TARGET_PROCESSOR=\"${CMAKE_SYSTEM_PROCESSOR}\"")
    set_target_properties(platest_benchmark PROPERTIES EXPORT_NAME benchmark CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
    install(TARGETS platest_benchmark EXPORT platestTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
endif()
if(PLATEST_BUILD_TESTS OR PLATEST_BUILD_EXAMPLES)
    add_executable(platest_example_benchmark examples/benchmark_cpu.cpp examples/benchmark_reset.cpp)
    target_link_libraries(platest_example_benchmark PRIVATE platest::benchmark platest::main)
    set(benchmark_report_dir "${CMAKE_CURRENT_BINARY_DIR}/benchmark-examples/$<CONFIG>")
    add_custom_target(platest_benchmark_example_reports
        COMMAND ${CMAKE_COMMAND} -E make_directory "${benchmark_report_dir}"
        COMMAND $<TARGET_FILE:platest_example_benchmark> --pt_benchmark --pt_filter=Example.sum_items.small
            --pt_bench_warmup=2 --pt_bench_iterations=32 --pt_bench_samples=9
            "--pt_html=${benchmark_report_dir}/sum-items.html"
            "--pt_bench_json=${benchmark_report_dir}/sum-items.json"
        COMMAND $<TARGET_FILE:platest_example_benchmark> --pt_benchmark --pt_filter=Example.sort_reset
            --pt_bench_warmup=2 --pt_bench_iterations=32 --pt_bench_samples=9
            "--pt_html=${benchmark_report_dir}/sort-reset.html"
            "--pt_bench_json=${benchmark_report_dir}/sort-reset.json"
        DEPENDS platest_example_benchmark USES_TERMINAL VERBATIM)
endif()
if(PLATEST_BUILD_TESTS OR PLATEST_BUILD_CTEST_REPORT)
    add_executable(platest_ctest_html tools/ctest_html.cpp)
    target_compile_features(platest_ctest_html PRIVATE cxx_std_11)
    if(WIN32)
        target_link_libraries(platest_ctest_html PRIVATE shell32)
    endif()
endif()
if(PLATEST_BUILD_CTEST_REPORT)
    install(TARGETS platest_ctest_html RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
if(PLATEST_BUILD_EXAMPLES)
    add_executable(platest_example_c examples/basic.c)
    target_link_libraries(platest_example_c PRIVATE platest::main)
    add_executable(platest_example_runner examples/custom_runner.c)
    target_link_libraries(platest_example_runner PRIVATE platest::platest)
    add_executable(platest_example_cpp examples/basic.cpp)
    target_compile_features(platest_example_cpp PRIVATE cxx_std_11)
    target_link_libraries(platest_example_cpp PRIVATE platest::main)
endif()
if(PLATEST_BUILD_TESTS)
    enable_testing()
    add_executable(platest_benchmark_probe tests/benchmark_probe.cpp)
    target_link_libraries(platest_benchmark_probe PRIVATE platest::benchmark platest::main)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)
        add_test(NAME platest.benchmark COMMAND ${CMAKE_COMMAND}
            "-Dexample=$<TARGET_FILE:platest_example_benchmark>"
            "-Dprobe=$<TARGET_FILE:platest_benchmark_probe>"
            "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/benchmark-check"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_benchmark.cmake)
        set_tests_properties(platest.benchmark PROPERTIES RUN_SERIAL TRUE TIMEOUT 60)
    endif()
    add_executable(platest_check_xml tests/check_xml.cpp)
    target_compile_features(platest_check_xml PRIVATE cxx_std_11)
    add_test(NAME platest.xml_validator COMMAND platest_check_xml --self-test)
    add_executable(platest_test_c tests/test_c.c)
    target_link_libraries(platest_test_c PRIVATE platest::main)
    add_executable(platest_test_c11 tests/test_c.c)
    target_compile_features(platest_test_c11 PRIVATE c_std_11)
    target_compile_definitions(platest_test_c11 PRIVATE PT_STRICT_C_INTEGERS=1)
    target_link_libraries(platest_test_c11 PRIVATE platest::main)
    add_executable(platest_test_cpp tests/test_cpp.cpp)
    target_compile_features(platest_test_cpp PRIVATE cxx_std_11)
    target_link_libraries(platest_test_cpp PRIVATE platest::main)
    add_executable(platest_probes tests/probes.cpp)
    target_compile_features(platest_probes PRIVATE cxx_std_11)
    target_link_libraries(platest_probes PRIVATE platest::main)
    add_executable(platest_runtime tests/runtime.c)
    target_link_libraries(platest_runtime PRIVATE platest::platest)
    add_test(NAME platest.c COMMAND platest_test_c)
    add_test(NAME platest.c11 COMMAND platest_test_c11)
    if(CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
        add_test(NAME platest.c_types COMMAND ${CMAKE_COMMAND}
            "-Dcc=${CMAKE_C_COMPILER}"
            "-Dinclude_dir=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/type-check"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_c_types.cmake)
    endif()
    add_test(NAME platest.cpp COMMAND platest_test_cpp)
    add_test(NAME platest.runtime COMMAND platest_runtime
        "${CMAKE_CURRENT_BINARY_DIR}/runtime-results.xml"
        "${CMAKE_CURRENT_BINARY_DIR}/runtime-results.html")
    add_test(NAME platest.behavior COMMAND ${CMAKE_COMMAND}
        "-Dc_binary=$<TARGET_FILE:platest_test_c>"
        "-Dcpp_binary=$<TARGET_FILE:platest_test_cpp>"
        "-Dprobes=$<TARGET_FILE:platest_probes>"
        "-Dxml_checker=$<TARGET_FILE:platest_check_xml>"
        "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/behavior-check"
        "-Dsource=${CMAKE_CURRENT_SOURCE_DIR}"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_behavior.cmake)
    add_test(NAME platest.ctest_html COMMAND ${CMAKE_COMMAND}
        "-Drenderer=$<TARGET_FILE:platest_ctest_html>"
        "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/ctest-html-check"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_ctest_html.cmake)
    add_executable(platest_report_api_probe tests/report_api_probe.c)
    target_link_libraries(platest_report_api_probe PRIVATE platest::platest)
    add_test(NAME platest.unicode_reports COMMAND ${CMAKE_COMMAND}
        "-Drunner=$<TARGET_FILE:platest_test_cpp>"
        "-Dapi_probe=$<TARGET_FILE:platest_report_api_probe>"
        "-Drenderer=$<TARGET_FILE:platest_ctest_html>"
        "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/unicode-check"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_unicode_reports.cmake)
    add_test(NAME platest.report_collision COMMAND ${CMAKE_COMMAND}
        "-Drunner=$<TARGET_FILE:platest_test_cpp>"
        "-Drenderer=$<TARGET_FILE:platest_ctest_html>"
        "-Dwindows=${WIN32}" "-Dunix=${UNIX}"
        "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/report-collision-check"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_report_collision.cmake)
    add_test(NAME platest.discovery COMMAND ${CMAKE_COMMAND}
        "-Dsource=${CMAKE_CURRENT_SOURCE_DIR}"
        "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/discovery-check"
        "-Dctest=${CMAKE_CTEST_COMMAND}"
        "-Dgenerator=${CMAKE_GENERATOR}"
        "-Dmake_program=${CMAKE_MAKE_PROGRAM}"
        "-Dcc=${CMAKE_C_COMPILER}"
        "-Dxml_checker=$<TARGET_FILE:platest_check_xml>"
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_discovery.cmake)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.21 AND (UNIX OR WIN32))
        add_executable(platest_parameter_probe tests/parameter_probe.cpp)
        target_compile_features(platest_parameter_probe PRIVATE cxx_std_11)
        target_link_libraries(platest_parameter_probe PRIVATE platest::main)
        add_executable(platest_ctest_crash_probe tests/ctest_crash_probe.c)
        target_compile_features(platest_ctest_crash_probe PRIVATE c_std_99)
        add_test(NAME platest.migration COMMAND ${CMAKE_COMMAND}
            "-Dsource=${CMAKE_CURRENT_SOURCE_DIR}"
            "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/migration-check"
            "-Dctest=${CMAKE_CTEST_COMMAND}"
            "-Dgenerator=${CMAKE_GENERATOR}"
            "-Dmake_program=${CMAKE_MAKE_PROGRAM}"
            "-Dparameter_probe=$<TARGET_FILE:platest_parameter_probe>"
            "-Dcrash_probe=$<TARGET_FILE:platest_ctest_crash_probe>"
            "-Drenderer=$<TARGET_FILE:platest_ctest_html>"
            "-Dxml_checker=$<TARGET_FILE:platest_check_xml>"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_migration.cmake)
        set(migration_probes platest_parameter_probe platest_ctest_crash_probe)
    endif()
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
        add_custom_target(platest_self_test_html
            COMMAND ${CMAKE_COMMAND}
                "-Dctest=${CMAKE_CTEST_COMMAND}"
                "-Dconfig=$<CONFIG>"
                "-Dbuild=${CMAKE_CURRENT_BINARY_DIR}"
                "-Drenderer=$<TARGET_FILE:platest_ctest_html>"
                "-Dtitle=platest self-tests"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/platestRunCTestReport.cmake
            DEPENDS platest_ctest_html platest_check_xml platest_test_c platest_test_c11
                    platest_test_cpp platest_probes platest_runtime platest_report_api_probe
                    platest_benchmark_probe platest_example_benchmark ${migration_probes}
            USES_TERMINAL VERBATIM)
    endif()
    if(NOT CMAKE_CONFIGURATION_TYPES)
        add_test(NAME platest.package COMMAND ${CMAKE_COMMAND}
            "-Dbuild=${CMAKE_CURRENT_BINARY_DIR}"
            "-Dsource=${CMAKE_CURRENT_SOURCE_DIR}"
            "-Dwork=${CMAKE_CURRENT_BINARY_DIR}/package check"
            "-Dctest=${CMAKE_CTEST_COMMAND}"
            "-Dcc=${CMAKE_C_COMPILER}"
            "-Dcxx=${CMAKE_CXX_COMPILER}"
            "-Dgenerator=${CMAKE_GENERATOR}"
            "-Dmake_program=${CMAKE_MAKE_PROGRAM}"
            "-Dexe_suffix=${CMAKE_EXECUTABLE_SUFFIX}"
            "-Dxml_checker=$<TARGET_FILE:platest_check_xml>"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_package.cmake)
    endif()
endif()

install(TARGETS platest platest_main EXPORT platestTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT platestTargets NAMESPACE platest:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/platest)
configure_package_config_file(cmake/platestConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/platestConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/platest)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/platestConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/platestConfig.cmake
              ${CMAKE_CURRENT_BINARY_DIR}/platestConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/platest)

install(FILES cmake/platestDiscoverTests.cmake cmake/platestAddTests.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/platest)
