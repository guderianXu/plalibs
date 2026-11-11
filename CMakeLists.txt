cmake_minimum_required(VERSION 3.25)
project(PlaCV VERSION 0.1.0 LANGUAGES CXX)
include(cmake/MSVCDependencies.cmake)
placvConfigureMsvcDependencies()
include(GNUInstallDirs)

option(PLACV_BUILD_TESTS "Build standard-library-only correctness tests" ON)
option(PLACV_BUILD_EXAMPLES "Build image inspection example" ON)
option(PLACV_WITH_CUDA "Enable CUDA image kernels using the public PlaMatrix Tensor backend" OFF)

add_library(placv
    src/core/image.cpp src/core/georeference.cpp src/gpu/image.cpp
    src/imgproc/point.cpp src/imgproc/channels.cpp src/imgproc/statistics.cpp src/imgproc/mask.cpp
    src/imgproc/resample.cpp src/imgproc/filters.cpp
    src/imgproc/output.cpp
    src/imgproc/neighborhood.cpp src/imgproc/morphology.cpp src/imgproc/bitwise.cpp
    src/imgproc/histogram.cpp src/imgproc/histogram_data.cpp src/imgproc/clahe.cpp
    src/imgproc/geometry.cpp src/imgproc/pyramid.cpp src/imgproc/transform.cpp
    src/io/image_reader.cpp src/io/raw_reader.cpp src/io/pnm_reader.cpp src/io/bmp_reader.cpp
    src/io/compressed_reader.cpp src/io/tiff_reader.cpp
    src/io/image_writer.cpp src/io/write_common.cpp src/io/write_formats.cpp
    src/io/write_png.cpp src/io/write_tiff.cpp src/io/write_tiff_metadata.cpp src/io/write_jpeg.cpp
    src/io/detail/file.cpp src/io/detail/tiff_directory.cpp src/io/detail/tiff_metadata.cpp
    src/io/codecs/inflate.cpp src/io/codecs/png.cpp
    src/io/codecs/jpeg.cpp src/io/codecs/jpeg_entropy.cpp src/io/codecs/jpeg_idct.cpp
    src/io/codecs/tiff_compression.cpp)
add_library(placv::placv ALIAS placv)
target_compile_features(placv PUBLIC cxx_std_20)
target_include_directories(placv PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
set_target_properties(placv PROPERTIES CXX_EXTENSIONS OFF WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(PLACV_WITH_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    find_package(plamatrix CONFIG REQUIRED)
    get_target_property(placv_backend_definitions plamatrix::plamatrix INTERFACE_COMPILE_DEFINITIONS)
    if(NOT "PLAMATRIX_WITH_CUDA=1" IN_LIST placv_backend_definitions)
        message(FATAL_ERROR "PLACV_WITH_CUDA requires a CUDA-enabled PlaMatrix package")
    endif()
    target_sources(placv PRIVATE src/gpu/transfer.cpp src/gpu/processing.cpp src/gpu/filters.cu src/gpu/geometry.cu)
    target_link_libraries(placv PRIVATE plamatrix::plamatrix CUDA::cudart)
    set_target_properties(placv PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
    target_compile_options(placv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>)
else()
    target_sources(placv PRIVATE src/gpu/unavailable.cpp)
endif()
target_compile_definitions(placv PRIVATE PLACV_WITH_CUDA=$<BOOL:${PLACV_WITH_CUDA}>)
if(MSVC)
    target_compile_options(placv PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/utf-8>)
    target_compile_options(placv PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
    target_compile_options(placv PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>)
endif()

if(PLACV_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
if(PLACV_BUILD_EXAMPLES)
    add_executable(placv_image_info examples/image_info.cpp)
    target_link_libraries(placv_image_info PRIVATE placv::placv)
endif()

include(CMakePackageConfigHelpers)
install(TARGETS placv EXPORT PlaCVTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(EXPORT PlaCVTargets NAMESPACE placv:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PlaCV)
configure_package_config_file(cmake/PlaCVConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/PlaCVConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PlaCV)
write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/PlaCVConfigVersion.cmake
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/PlaCVConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/PlaCVConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/PlaCV)
