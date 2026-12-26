cmake_minimum_required(VERSION 3.25)
project(PlaMatch VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)
option(PLAMATCH_BUILD_TESTS "Build correctness and codec differential tests" ON)
option(PLAMATCH_BUILD_TOOLS "Build the standalone matching CLI" ON)
option(PLAMATCH_ENABLE_X86_SIMD "Enable runtime-dispatched x86-64 CPU kernels" ON)
option(PLAMATCH_BUILD_BENCHMARKS "Build reproducible extraction/matching benchmarks" OFF)
option(PLAMATCH_WITH_PLAMATRIX "Use public PlaMatrix Tensor APIs for HCT/SIFT scale space, detection and matching" OFF)
option(PLAMATCH_TEST_REQUIRE_GPU "Fail Tensor tests if PlaMatrix cannot select a GPU" OFF)
option(PLAMATCH_ENABLE_ASAN "Instrument PlaMatch, CLI and tests with AddressSanitizer" OFF)
set(PLAMATCH_PLAMATRIX_SOURCE_DIR "" CACHE PATH "Optional existing PlaMatrix source tree")
if(PLAMATCH_TEST_REQUIRE_GPU AND NOT PLAMATCH_WITH_PLAMATRIX)
    message(FATAL_ERROR "PLAMATCH_TEST_REQUIRE_GPU requires PLAMATCH_WITH_PLAMATRIX")
endif()

add_library(plamatch
    src/image.cpp src/image_ops.cpp src/features.cpp src/geometry.cpp src/geometry_fit.cpp
    src/codecs/inflate.cpp src/codecs/png.cpp
    src/codecs/jpeg.cpp src/codecs/jpeg_entropy.cpp src/codecs/jpeg_idct.cpp
    src/codecs/samples.cpp src/codecs/pnm.cpp src/codecs/bmp.cpp
    src/codecs/tiff.cpp src/codecs/tiff_directory.cpp src/codecs/tiff_compression.cpp
    src/hct/detector.cpp src/hct/descriptor.cpp src/hct/extractor.cpp src/hct/pyramid.cpp
    src/hct/index.cpp src/hct/matcher.cpp src/hct/local_filter.cpp src/hct/guided.cpp
    src/sift/detector.cpp src/sift/descriptor.cpp src/sift/extractor.cpp src/sift/matcher.cpp
    src/sift/search.cpp)
add_library(PlaMatch::plamatch ALIAS plamatch)
target_link_libraries(plamatch PRIVATE Threads::Threads)
target_compile_features(plamatch PUBLIC cxx_std_20)
if(NOT PLAMATCH_ENABLE_X86_SIMD)
    target_compile_definitions(plamatch PRIVATE PLAMATCH_DISABLE_X86_SIMD=1)
endif()
target_include_directories(plamatch PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(plamatch PROPERTIES CXX_EXTENSIONS OFF WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(MSVC)
    target_compile_options(plamatch PRIVATE /W4 /permissive- /utf-8 /fp:precise)
else()
    target_compile_options(plamatch PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
endif()
if(PLAMATCH_ENABLE_ASAN)
    if(MSVC)
        target_compile_options(plamatch PUBLIC /fsanitize=address /Zi)
        target_link_options(plamatch PUBLIC /DEBUG /INCREMENTAL:NO)
    else()
        target_compile_options(plamatch PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(plamatch PUBLIC -fsanitize=address,undefined)
    endif()
endif()
if(PLAMATCH_WITH_PLAMATRIX)
    if(NOT TARGET plamatrix::plamatrix)
        if(PLAMATCH_PLAMATRIX_SOURCE_DIR)
            add_subdirectory("${PLAMATCH_PLAMATRIX_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/plamatrix")
        else()
            find_package(plamatrix CONFIG REQUIRED)
        endif()
    endif()
    target_sources(plamatch PRIVATE
        src/compute/tensor_backend.cpp src/compute/tensor_image.cpp src/compute/tensor_extrema.cpp src/compute/tensor_matching.cpp
        src/compute/tensor_order.cpp src/compute/tensor_refine.cpp src/compute/tensor_orientation.cpp
        src/compute/tensor_export.cpp src/hct/tensor_selector.cpp
        src/compute/tensor_match_io.cpp src/hct/tensor_local_filter.cpp
        src/hct/tensor_descriptor.cpp src/sift/tensor_descriptor.cpp
        src/sift/tensor_pyramid.cpp src/hct/tensor_pyramid.cpp
        src/sift/plamatrix_matching.cpp src/hct/plamatrix_matching.cpp)
    target_link_libraries(plamatch PRIVATE plamatrix::plamatrix)
    target_compile_definitions(plamatch PRIVATE PLAMATCH_HAS_PLAMATRIX=1)
endif()

if(PLAMATCH_BUILD_BENCHMARKS)
    add_executable(plamatch_hct_profile benchmarks/hct_profile.cpp)
    target_link_libraries(plamatch_hct_profile PRIVATE PlaMatch::plamatch)
    add_executable(plamatch_hct_extraction benchmarks/hct_extraction.cpp)
    target_link_libraries(plamatch_hct_extraction PRIVATE PlaMatch::plamatch)
    add_executable(plamatch_benchmark benchmarks/small_images.cpp)
    target_link_libraries(plamatch_benchmark PRIVATE PlaMatch::plamatch)
    add_executable(plamatch_matching_benchmark benchmarks/matching.cpp)
    target_link_libraries(plamatch_matching_benchmark PRIVATE PlaMatch::plamatch)
    if(PLAMATCH_WITH_PLAMATRIX)
        target_link_libraries(plamatch_hct_profile PRIVATE plamatrix::plamatrix)
        target_compile_definitions(plamatch_hct_profile PRIVATE PLAMATCH_BENCHMARK_TENSOR=1)
        target_link_libraries(plamatch_matching_benchmark PRIVATE plamatrix::plamatrix)
        target_compile_definitions(plamatch_matching_benchmark PRIVATE PLAMATCH_BENCHMARK_TENSOR=1)
        add_executable(plamatch_scale_benchmark benchmarks/scaled_images.cpp)
        target_link_libraries(plamatch_scale_benchmark PRIVATE PlaMatch::plamatch plamatrix::plamatrix)
        add_executable(plamatch_tensor_diagnostics benchmarks/tensor_diagnostics.cpp
            benchmarks/tensor_stability.cpp benchmarks/tensor_primitives.cpp benchmarks/tensor_compaction.cpp
            benchmarks/tensor_histogram.cpp)
        target_link_libraries(plamatch_tensor_diagnostics PRIVATE PlaMatch::plamatch plamatrix::plamatrix)
    endif()
endif()

if(PLAMATCH_BUILD_TOOLS OR PLAMATCH_BUILD_TESTS)
    add_executable(plamatch_cli examples/match_images.cpp)
    target_link_libraries(plamatch_cli PRIVATE PlaMatch::plamatch)
endif()
if(PLAMATCH_BUILD_TESTS)
    enable_testing()
    if(TARGET plamatch_tensor_diagnostics)
        get_target_property(plamatch_backend_definitions plamatrix::plamatrix INTERFACE_COMPILE_DEFINITIONS)
    endif()
    if(TARGET plamatch_tensor_diagnostics AND "PLAMATRIX_WITH_CUDA=1" IN_LIST plamatch_backend_definitions)
        add_test(NAME PlaMatchCudaRepeatability COMMAND plamatch_tensor_diagnostics
            --mode stability --iterations 3 --size 96 --require-cuda
            --output-dir "${CMAKE_CURRENT_SOURCE_DIR}/build/tmp/cuda-performance/ctest")
    endif()
    add_executable(plamatch_tests tests/test_algorithms.cpp)
    target_link_libraries(plamatch_tests PRIVATE PlaMatch::plamatch)
    if(PLAMATCH_WITH_PLAMATRIX)
        target_compile_definitions(plamatch_tests PRIVATE PLAMATCH_TEST_PLAMATRIX=1)
    endif()
    add_test(NAME PlaMatchAlgorithms COMMAND plamatch_tests)
    add_executable(plamatch_hct_parallel_tests tests/test_hct_parallel.cpp)
    target_link_libraries(plamatch_hct_parallel_tests PRIVATE PlaMatch::plamatch)
    add_test(NAME PlaMatchHctParallel COMMAND plamatch_hct_parallel_tests)
    add_executable(plamatch_cpu_pyramid_forest_tests tests/test_cpu_pyramid_forest.cpp)
    target_link_libraries(plamatch_cpu_pyramid_forest_tests PRIVATE PlaMatch::plamatch)
    add_test(NAME PlaMatchCpuPyramidForest COMMAND plamatch_cpu_pyramid_forest_tests)
    add_executable(plamatch_hct_scale_space_tests tests/test_hct_scale_space.cpp)
    target_link_libraries(plamatch_hct_scale_space_tests PRIVATE PlaMatch::plamatch)
    add_test(NAME PlaMatchHctScaleSpace COMMAND plamatch_hct_scale_space_tests)
    add_executable(plamatch_guided_tests tests/test_guided_hct.cpp)
    target_link_libraries(plamatch_guided_tests PRIVATE PlaMatch::plamatch)
    add_test(NAME PlaMatchGuidedHct COMMAND plamatch_guided_tests)
    add_executable(plamatch_geometry_tests tests/test_geometry.cpp)
    target_link_libraries(plamatch_geometry_tests PRIVATE PlaMatch::plamatch)
    add_test(NAME PlaMatchGeometry COMMAND plamatch_geometry_tests)
    if(PLAMATCH_WITH_PLAMATRIX)
        add_executable(plamatch_tensor_tests tests/test_tensor_pipeline.cpp)
        target_link_libraries(plamatch_tensor_tests PRIVATE PlaMatch::plamatch plamatrix::plamatrix)
        add_executable(plamatch_tensor_stages tests/test_tensor_stages.cpp)
        target_link_libraries(plamatch_tensor_stages PRIVATE PlaMatch::plamatch plamatrix::plamatrix)
        add_executable(plamatch_tensor_postprocess tests/test_tensor_postprocess.cpp)
        target_link_libraries(plamatch_tensor_postprocess PRIVATE PlaMatch::plamatch plamatrix::plamatrix)
        if(PLAMATCH_TEST_REQUIRE_GPU)
            add_test(NAME PlaMatchTensorPipeline COMMAND plamatch_tensor_tests --require-gpu)
            add_test(NAME PlaMatchTensorStages COMMAND plamatch_tensor_stages --require-gpu)
            add_test(NAME PlaMatchTensorPostprocess COMMAND plamatch_tensor_postprocess --require-gpu)
        else()
            add_test(NAME PlaMatchTensorPipeline COMMAND plamatch_tensor_tests)
            add_test(NAME PlaMatchTensorStages COMMAND plamatch_tensor_stages)
            add_test(NAME PlaMatchTensorPostprocess COMMAND plamatch_tensor_postprocess)
        endif()
        if(PLAMATRIX_WITH_VULKAN)
            set_tests_properties(PlaMatchAlgorithms PlaMatchTensorPipeline PlaMatchTensorStages PlaMatchTensorPostprocess PROPERTIES
                ENVIRONMENT "PLAMATRIX_VULKAN_SHADER_DIR=${CMAKE_CURRENT_BINARY_DIR}/plamatrix/vulkan-shaders")
            if(PLAMATCH_TEST_REQUIRE_GPU)
                add_test(NAME PlaMatchTensorNoShaderInt64 COMMAND plamatch_tensor_tests --require-gpu)
                set_tests_properties(PlaMatchTensorNoShaderInt64 PROPERTIES ENVIRONMENT
                    "PLAMATRIX_VULKAN_SHADER_DIR=${CMAKE_CURRENT_BINARY_DIR}/plamatrix/vulkan-shaders;PLAMATRIX_VULKAN_DISABLE_SHADER_INT64=1")
                add_test(NAME PlaMatchTensorPostprocessNoShaderInt64 COMMAND plamatch_tensor_postprocess --require-gpu)
                set_tests_properties(PlaMatchTensorPostprocessNoShaderInt64 PROPERTIES ENVIRONMENT
                    "PLAMATRIX_VULKAN_SHADER_DIR=${CMAKE_CURRENT_BINARY_DIR}/plamatrix/vulkan-shaders;PLAMATRIX_VULKAN_DISABLE_SHADER_INT64=1")
            endif()
        endif()
    endif()
    set(PLAMATCH_TEST_PYTHON "" CACHE FILEPATH "Python with Pillow, NumPy and tifffile for codec verification")
    if(NOT PLAMATCH_TEST_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv/Scripts/python.exe")
        set(PLAMATCH_TEST_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv/Scripts/python.exe")
    endif()
    if(NOT PLAMATCH_TEST_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv/bin/python3")
        set(PLAMATCH_TEST_PYTHON "${CMAKE_CURRENT_SOURCE_DIR}/../../.venv/bin/python3")
    endif()
    if(PLAMATCH_TEST_PYTHON)
        add_test(NAME PlaMatchBoundaries COMMAND "${PLAMATCH_TEST_PYTHON}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_boundaries.py")
        add_test(NAME PlaMatchCodecs COMMAND "${PLAMATCH_TEST_PYTHON}"
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_codecs.py" --cli "$<TARGET_FILE:plamatch_cli>"
            --work-dir "${CMAKE_CURRENT_SOURCE_DIR}/build/tmp/hct-sift/codec-tests")
        add_test(NAME PlaMatchCommonFormats COMMAND "${PLAMATCH_TEST_PYTHON}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_common_formats.py" --cli "$<TARGET_FILE:plamatch_cli>"
            --work-dir "${CMAKE_CURRENT_SOURCE_DIR}/build/tmp/common-formats/codec-tests")
    else()
        message(STATUS "Codec tests require PLAMATCH_TEST_PYTHON with Pillow, NumPy and tifffile; not registered")
    endif()
    if(MSVC AND PLAMATCH_ENABLE_ASAN)
        get_filename_component(_plamatch_msvc_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
        get_property(_plamatch_tests DIRECTORY PROPERTY TESTS)
        set_tests_properties(${_plamatch_tests} PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${_plamatch_msvc_bin}")
    endif()
endif()

install(TARGETS plamatch EXPORT PlaMatchTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} PATTERN "tensor.h" EXCLUDE)
if(PLAMATCH_WITH_PLAMATRIX)
    install(FILES include/plamatch/tensor.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/plamatch)
endif()
install(EXPORT PlaMatchTargets NAMESPACE PlaMatch:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PlaMatch)
configure_package_config_file(cmake/PlaMatchConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/PlaMatchConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PlaMatch)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/PlaMatchConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/PlaMatchConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/PlaMatchConfigVersion.cmake" DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PlaMatch)
