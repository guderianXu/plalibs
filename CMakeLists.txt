cmake_minimum_required(VERSION 3.16)
project(platest VERSION 0.3.0 LANGUAGES C)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(cmake/platestDiscoverTests.cmake)
option(PLATEST_BUILD_TESTS "Build platest's own tests (requires C++11)" OFF)
option(PLATEST_BUILD_EXAMPLES "Build C and C++ examples" OFF)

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

if(PLATEST_BUILD_TESTS OR PLATEST_BUILD_EXAMPLES)
    enable_language(CXX)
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
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/check_behavior.cmake)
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
