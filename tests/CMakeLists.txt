add_executable(placv_tests test_main.cpp test_image.cpp test_readers.cpp test_codecs.cpp
    test_processing.cpp test_spatial.cpp test_statistics.cpp test_destination.cpp test_resample_destination.cpp
    test_simple_api.cpp test_api_workflow.cpp test_extended_processing.cpp test_geometry.cpp test_writers.cpp test_gpu.cpp test_geotiff.cpp
    test_temporary_input.cpp test_mask.cpp test_options_transform.cpp test_reuse.cpp test_histogram.cpp test_error_color_context.cpp)
target_link_libraries(placv_tests PRIVATE placv::placv)
target_compile_definitions(placv_tests PRIVATE PLACV_TEST_CUDA=$<BOOL:${PLACV_WITH_CUDA}>)
if(MSVC)
    target_compile_options(placv_tests PRIVATE /W4 /permissive- /utf-8)
endif()
foreach(group image readers codecs processing spatial statistics destination resample_destination simple_api api_workflow extended_processing geometry writers gpu geotiff temporary_input mask options_transform reuse histogram error_color_context)
    add_test(NAME placv.${group} COMMAND placv_tests ${group} "${CMAKE_CURRENT_BINARY_DIR}/data/${group}")
endforeach()
