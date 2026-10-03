cmake_minimum_required(VERSION 3.25)

project(plasfm VERSION 0.1.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    # PlaCamera uses SIMD clauses in public numeric headers. MSVC requires
    # the experimental OpenMP switch when those headers are instantiated.
    set(OpenMP_CXX_FLAGS "/openmp:experimental" CACHE STRING
        "OpenMP C++ flags with SIMD support on MSVC" FORCE)
endif()

option(PLASFM_BUILD_TESTS "Build PlaSFM tests" ${BUILD_TESTING})
set(PLASFM_PLA_ROOT "" CACHE PATH
    "Optional PlaScan third-party root containing placamera, plabundle, plamatrix and placoordinate")
set(_plasfm_install_default ON)
if(PLASFM_PLA_ROOT)
    set(_plasfm_install_default OFF)
endif()
option(PLASFM_INSTALL "Generate PlaSFM install rules" ${_plasfm_install_default})

if(PLASFM_PLA_ROOT)
    if(NOT TARGET placoordinate::types)
        set(PLACOORDINATE_BUILD_GDAL OFF CACHE BOOL "" FORCE)
        set(PLACOORDINATE_BUILD_PRESETS OFF CACHE BOOL "" FORCE)
        set(PLACOORDINATE_BUILD_STATE OFF CACHE BOOL "" FORCE)
        set(PLACOORDINATE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(PLACOORDINATE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        add_subdirectory("${PLASFM_PLA_ROOT}/placoordinate"
                         "${CMAKE_CURRENT_BINARY_DIR}/_deps/placoordinate"
                         EXCLUDE_FROM_ALL)
    endif()
    if(NOT TARGET plamatrix::plamatrix)
        set(PLAMATRIX_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(PLAMATRIX_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        add_subdirectory("${PLASFM_PLA_ROOT}/plamatrix"
                         "${CMAKE_CURRENT_BINARY_DIR}/_deps/plamatrix"
                         EXCLUDE_FROM_ALL)
    endif()
    if(NOT TARGET placamera::placamera)
        set(PLACAMERA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(PLACAMERA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(PLACAMERA_BUILD_STATE OFF CACHE BOOL "" FORCE)
        set(PLACAMERA_BUILD_REFERENCE OFF CACHE BOOL "" FORCE)
        set(PLACAMERA_BUILD_GDAL OFF CACHE BOOL "" FORCE)
        add_subdirectory("${PLASFM_PLA_ROOT}/placamera"
                         "${CMAKE_CURRENT_BINARY_DIR}/_deps/placamera"
                         EXCLUDE_FROM_ALL)
    endif()
    if(NOT TARGET plabundle::plabundle)
        if(EXISTS "${PLASFM_PLA_ROOT}/plabundle/src/camera/CameraState.h" AND
           NOT EXISTS "${PLASFM_PLA_ROOT}/placamera/include/placamera/bundle_linearization.h")
            message(FATAL_ERROR
                "The PlaBundle and PlaCamera source trees are from incompatible revisions: "
                "plabundle requires placamera/bundle_linearization.h. Use a matched installed "
                "PLA prefix or update both source trees together.")
        endif()
        set(PLABUNDLE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(PLABUNDLE_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        set(PLABUNDLE_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(PLABUNDLE_PLAMATRIX_SOURCE_DIR "${PLASFM_PLA_ROOT}/plamatrix"
            CACHE PATH "" FORCE)
        set(PLABUNDLE_PLACAMERA_SOURCE_DIR "${PLASFM_PLA_ROOT}/placamera"
            CACHE PATH "" FORCE)
        set(PLABUNDLE_PLACOORDINATE_SOURCE_DIR "${PLASFM_PLA_ROOT}/placoordinate"
            CACHE PATH "" FORCE)
        add_subdirectory("${PLASFM_PLA_ROOT}/plabundle"
                         "${CMAKE_CURRENT_BINARY_DIR}/_deps/plabundle"
                         EXCLUDE_FROM_ALL)
    endif()
else()
    find_package(placoordinate CONFIG REQUIRED COMPONENTS types)
    find_package(plamatrix CONFIG REQUIRED)
    find_package(placamera CONFIG REQUIRED)
    find_package(plabundle CONFIG REQUIRED)
endif()

foreach(_plasfm_target IN ITEMS
        placoordinate::types
        placamera::placamera
        plamatrix::plamatrix
        plabundle::plabundle)
    if(NOT TARGET ${_plasfm_target})
        message(FATAL_ERROR "PlaSFM requires target ${_plasfm_target}")
    endif()
endforeach()

configure_file(
    include/plasfm/version.hpp.in
    "${CMAKE_CURRENT_BINARY_DIR}/generated/plasfm/version.hpp"
    @ONLY)

add_library(plasfm STATIC
    src/api.cpp
    src/bundle/frame_bundle.cpp
    src/components/component_graph.cpp
    src/components/sim3_fit.cpp
    src/geometry/camera_geometry.cpp
    src/initialization/initial_pair.cpp
    src/initialization/initial_pair_trial.cpp
    src/initialization/five_point_essential.cpp
    src/initialization/two_view_initialize.cpp
    src/registration/resection.cpp
    src/registration/incremental.cpp
    src/tracks/track_graph.cpp
)
add_library(plasfm::plasfm ALIAS plasfm)

target_compile_features(plasfm PUBLIC cxx_std_20)
target_include_directories(plasfm
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(plasfm
    PUBLIC
        placamera::placamera
        plabundle::plabundle
        placoordinate::types
    PRIVATE
        plamatrix::plamatrix
)

set_target_properties(plasfm PROPERTIES
    CXX_EXTENSIONS OFF
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    EXPORT_NAME plasfm
)

if(PLASFM_BUILD_TESTS)
    enable_testing()
    add_executable(plasfm_api_contract_test tests/api_contract_test.cpp)
    target_link_libraries(plasfm_api_contract_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_api_contract_test COMMAND plasfm_api_contract_test)

    add_executable(plasfm_dependency_smoke_test tests/dependency_smoke_test.cpp)
    target_link_libraries(plasfm_dependency_smoke_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_dependency_smoke_test COMMAND plasfm_dependency_smoke_test)

    add_executable(plasfm_track_graph_test tests/track_graph_test.cpp)
    target_link_libraries(plasfm_track_graph_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_track_graph_test COMMAND plasfm_track_graph_test)

    add_executable(plasfm_component_graph_test tests/component_graph_test.cpp)
    target_link_libraries(plasfm_component_graph_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_component_graph_test COMMAND plasfm_component_graph_test)

    add_executable(plasfm_component_reconstruction_test tests/component_reconstruction_test.cpp)
    target_link_libraries(plasfm_component_reconstruction_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_component_reconstruction_test COMMAND plasfm_component_reconstruction_test)

    add_executable(plasfm_sim3_fit_test tests/sim3_fit_test.cpp)
    target_link_libraries(plasfm_sim3_fit_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_sim3_fit_test COMMAND plasfm_sim3_fit_test)

    add_executable(plasfm_camera_geometry_test tests/camera_geometry_test.cpp)
    target_link_libraries(plasfm_camera_geometry_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_camera_geometry_test COMMAND plasfm_camera_geometry_test)

    add_executable(plasfm_initial_pair_test tests/initial_pair_test.cpp)
    target_link_libraries(plasfm_initial_pair_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_initial_pair_test COMMAND plasfm_initial_pair_test)

    add_executable(plasfm_initial_pair_trial_test tests/initial_pair_trial_test.cpp)
    target_link_libraries(plasfm_initial_pair_trial_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_initial_pair_trial_test COMMAND plasfm_initial_pair_trial_test)

    add_executable(plasfm_initial_pair_differential_test tests/initial_pair_differential_test.cpp)
    target_link_libraries(plasfm_initial_pair_differential_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_initial_pair_differential_test COMMAND plasfm_initial_pair_differential_test)

    add_executable(plasfm_two_view_initialization_test tests/two_view_initialization_test.cpp)
    target_link_libraries(plasfm_two_view_initialization_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_two_view_initialization_test COMMAND plasfm_two_view_initialization_test)

    add_executable(plasfm_pipeline_publication_test tests/pipeline_publication_test.cpp)
    target_link_libraries(plasfm_pipeline_publication_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_pipeline_publication_test COMMAND plasfm_pipeline_publication_test)

    add_executable(plasfm_incremental_registration_test tests/incremental_registration_test.cpp)
    target_link_libraries(plasfm_incremental_registration_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_incremental_registration_test COMMAND plasfm_incremental_registration_test)

    add_executable(plasfm_five_point_differential_test tests/five_point_differential_test.cpp)
    target_link_libraries(plasfm_five_point_differential_test PRIVATE plasfm::plasfm plamatrix::plamatrix)
    add_test(NAME plasfm_five_point_differential_test COMMAND plasfm_five_point_differential_test)

    add_executable(plasfm_bundle_problem_test tests/bundle_problem_test.cpp)
    target_link_libraries(plasfm_bundle_problem_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_bundle_problem_test COMMAND plasfm_bundle_problem_test)

    add_executable(plasfm_registration_test tests/registration_test.cpp)
    target_link_libraries(plasfm_registration_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_registration_test COMMAND plasfm_registration_test)

    add_executable(plasfm_serialized_fixture_test tests/serialized_fixture_test.cpp)
    target_compile_definitions(plasfm_serialized_fixture_test PRIVATE
        PLASFM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    target_link_libraries(plasfm_serialized_fixture_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_serialized_fixture_test COMMAND plasfm_serialized_fixture_test)

endif()

if(PLASFM_INSTALL)
    install(TARGETS plasfm
        EXPORT plasfmTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(DIRECTORY include/plasfm DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
            PATTERN "version.hpp.in" EXCLUDE)
    install(DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated/plasfm"
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/plasfmConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion)
    configure_package_config_file(
        cmake/plasfmConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/plasfmConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/plasfm)
    install(EXPORT plasfmTargets
        FILE plasfmTargets.cmake
        NAMESPACE plasfm::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/plasfm)
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/plasfmConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/plasfmConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/plasfm)
endif()
