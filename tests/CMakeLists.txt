find_package(platest 0.3 CONFIG REQUIRED)

add_executable(placv_tests platest_main.cpp platest_legacy.cpp platest_cases.cpp test_codec_robustness.cpp
    test_processing_precision.cpp test_mask_fast.cpp test_mean_precision.cpp test_tiled_workflow.cpp test_operator_optimization.cpp
    test_image.cpp test_readers.cpp test_codecs.cpp
    test_processing.cpp test_spatial.cpp test_statistics.cpp test_destination.cpp test_resample_destination.cpp
    test_simple_api.cpp test_api_workflow.cpp test_extended_processing.cpp test_geometry.cpp test_writers.cpp test_gpu.cpp test_geotiff.cpp test_tiff_pyramid.cpp
    test_temporary_input.cpp test_mask.cpp test_options_transform.cpp test_reuse.cpp test_histogram.cpp test_error_color_context.cpp)
target_link_libraries(placv_tests PRIVATE placv::placv platest::platest)
if(PLACV_WITH_CUDA)
    target_link_libraries(placv_tests PRIVATE plamatrix::plamatrix)
endif()
target_compile_definitions(placv_tests PRIVATE PLACV_TEST_CUDA=$<BOOL:${PLACV_WITH_CUDA}>)
set_target_properties(placv_tests PROPERTIES CXX_EXTENSIONS OFF)
if(MSVC)
    target_compile_options(placv_tests PRIVATE /W4 /permissive- /utf-8)
else()
    target_compile_options(placv_tests PRIVATE -Wall -Wextra -Wpedantic)
endif()

platest_discover_tests(placv_tests TEST_PREFIX placv.
    EXTRA_ARGS "--placv_data=${CMAKE_CURRENT_BINARY_DIR}/data/platest"
    XML_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/platest-results"
    PROPERTIES TIMEOUT 60 RESOURCE_LOCK placv_platest_data)
