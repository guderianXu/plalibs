cmake_minimum_required(VERSION 3.25)

project(plasfm VERSION 0.2.0 LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(PLASFM_BUILD_TESTS "Build PlaSFM tests" ${BUILD_TESTING})
option(PLASFM_WITH_PHOTOS "Build the optional PlaMatch HCT photo pipeline and CLI" OFF)
option(PLASFM_TEST_REQUIRE_GPU "Exercise Guided HCT on CUDA in the six-photo integration test" OFF)
set(PLASFM_PLAMATCH_SOURCE_DIR "" CACHE PATH "PlaMatch sources with guided HCT (or use find_package)")
set(PLASFM_PLA_ROOT "" CACHE PATH
    "Optional PlaScan third-party root containing placamera, plabundle, plamatrix and placoordinate")
set(_plasfm_install_default ON)
if(PLASFM_PLA_ROOT)
    set(_plasfm_install_default OFF)
endif()
option(PLASFM_INSTALL "Generate PlaSFM install rules" ${_plasfm_install_default})

if(PLASFM_PLA_ROOT)
    # A source build can also install the full dependency chain. Set defaults
    # only for dependencies owned by this build and honor explicit cache options.
    set(_plasfm_source_visibility EXCLUDE_FROM_ALL)
    if(PLASFM_INSTALL)
        set(_plasfm_source_visibility)
        foreach(_dependency IN ITEMS PLACOORDINATE PLACAMERA PLABUNDLE)
            if(NOT DEFINED ${_dependency}_INSTALL)
                set(${_dependency}_INSTALL ON)
            endif()
        endforeach()
    endif()
    foreach(_option IN ITEMS
            PLACOORDINATE_BUILD_GDAL PLACOORDINATE_BUILD_PRESETS PLACOORDINATE_BUILD_STATE
            PLACAMERA_BUILD_STATE PLACAMERA_BUILD_REFERENCE PLACAMERA_BUILD_GDAL)
        if(NOT DEFINED ${_option})
            set(${_option} OFF)
        endif()
    endforeach()

    if(NOT TARGET placoordinate::types)
        add_subdirectory("${PLASFM_PLA_ROOT}/placoordinate"
                         "${CMAKE_CURRENT_BINARY_DIR}/_deps/placoordinate"
                         ${_plasfm_source_visibility})
    endif()
    if(NOT TARGET plamatrix::plamatrix)
        add_subdirectory("${PLASFM_PLA_ROOT}/plamatrix"
                         "${CMAKE_CURRENT_BINARY_DIR}/_deps/plamatrix"
                         ${_plasfm_source_visibility})
    endif()
    if(NOT TARGET placamera::placamera)
        add_subdirectory("${PLASFM_PLA_ROOT}/placamera"
                         "${CMAKE_CURRENT_BINARY_DIR}/_deps/placamera"
                         ${_plasfm_source_visibility})
    endif()
    if(NOT TARGET plabundle::plabundle)
        add_subdirectory("${PLASFM_PLA_ROOT}/plabundle"
                         "${CMAKE_CURRENT_BINARY_DIR}/_deps/plabundle"
                         ${_plasfm_source_visibility})
    endif()
else()
    find_package(placoordinate 0.1 CONFIG REQUIRED COMPONENTS types)
    find_package(plamatrix 1.1.1 CONFIG REQUIRED)
    find_package(placamera 0.2 CONFIG REQUIRED)
    find_package(plabundle 0.2 CONFIG REQUIRED)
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
    src/quality.cpp
    src/calibration.cpp
    src/components/world_alignment.cpp
    src/bundle/frame_bundle.cpp
    src/bundle/input_poses.cpp
    src/bundle/frame_structure.cpp
    src/components/component_graph.cpp
    src/components/recovery.cpp
    src/components/cross_resection.cpp
    src/components/sim3_fit.cpp
    src/geometry/camera_geometry.cpp
    src/geometry/real_roots.cpp
    src/initialization/initial_pair.cpp
    src/initialization/initial_pair_trial.cpp
    src/initialization/five_point_essential.cpp
    src/initialization/two_view_initialize.cpp
    src/initialization/track_pair.cpp
    src/initialization/inverse_depth.cpp
    src/registration/resection.cpp
    src/registration/evidence.cpp
    src/registration/incremental.cpp
    src/registration/frame_tracks.cpp
    src/registration/p3p.cpp
    src/tracks/track_graph.cpp
)
add_library(plasfm::plasfm ALIAS plasfm)

target_compile_features(plasfm PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(plasfm PRIVATE /utf-8)
endif()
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

if(PLASFM_WITH_PHOTOS)
    if(NOT TARGET PlaMatch::plamatch)
        if(PLASFM_PLAMATCH_SOURCE_DIR)
            foreach(flag IN ITEMS PLAMATCH_BUILD_TESTS PLAMATCH_BUILD_TOOLS PLAMATCH_BUILD_BENCHMARKS)
                if(NOT DEFINED ${flag})
                    set(${flag} OFF)
                endif()
            endforeach()
            add_subdirectory("${PLASFM_PLAMATCH_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/_deps/plamatch")
        else()
            find_package(PlaMatch CONFIG REQUIRED)
        endif()
    endif()
    add_library(plasfm_photos_lib STATIC src/photos/photos.cpp src/photos/photo_tracks.cpp
        src/photos/self_calibration.cpp)
    set_target_properties(plasfm_photos_lib PROPERTIES EXPORT_NAME photos)
    add_library(plasfm::photos ALIAS plasfm_photos_lib)
    target_link_libraries(plasfm_photos_lib PUBLIC plasfm::plasfm PRIVATE PlaMatch::plamatch)
    if(MSVC)
        target_compile_options(plasfm_photos_lib PRIVATE /utf-8 /fp:precise)
    else()
        target_compile_options(plasfm_photos_lib PRIVATE -ffp-contract=off)
    endif()
    add_executable(plasfm_photos tools/photos.cpp tools/photo_export.cpp)
    target_link_libraries(plasfm_photos PRIVATE plasfm::photos)
endif()

if(PLASFM_BUILD_TESTS)
    enable_testing()
    # Most PlaSFM tests use assert. Keep their checks active in Release too.
    if(MSVC)
        # Avoid the D9025 warning from mixing /DNDEBUG and /UNDEBUG.
        add_compile_options(/utf-8 "/FI${CMAKE_CURRENT_SOURCE_DIR}/tests/enable_assertions.hpp")
    else()
        add_compile_options(-UNDEBUG)
    endif()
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

    add_executable(plasfm_frame_structure_test tests/frame_structure_test.cpp)
    target_link_libraries(plasfm_frame_structure_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_frame_structure_test COMMAND plasfm_frame_structure_test)

    add_executable(plasfm_world_alignment_test tests/world_alignment_test.cpp)
    target_link_libraries(plasfm_world_alignment_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_world_alignment_test COMMAND plasfm_world_alignment_test)

    add_executable(plasfm_calibration_groups_test tests/calibration_groups_test.cpp)
    target_link_libraries(plasfm_calibration_groups_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_calibration_groups_test COMMAND plasfm_calibration_groups_test)

    add_executable(plasfm_weak_graph_test tests/weak_graph_test.cpp)
    target_link_libraries(plasfm_weak_graph_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_weak_graph_test COMMAND plasfm_weak_graph_test)

    add_executable(plasfm_external_matches_test tests/external_matches_test.cpp)
    target_link_libraries(plasfm_external_matches_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_external_matches_test COMMAND plasfm_external_matches_test)
    set_tests_properties(plasfm_external_matches_test PROPERTIES TIMEOUT 30)

    add_executable(plasfm_raw_pipeline_test tests/raw_pipeline_test.cpp)
    target_link_libraries(plasfm_raw_pipeline_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_raw_pipeline_test COMMAND plasfm_raw_pipeline_test)

    add_executable(plasfm_registration_test tests/registration_test.cpp)
    target_link_libraries(plasfm_registration_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_registration_test COMMAND plasfm_registration_test)

    add_executable(plasfm_serialized_fixture_test tests/serialized_fixture_test.cpp tests/metashape_alignment.cpp)
    target_compile_definitions(plasfm_serialized_fixture_test PRIVATE
        PLASFM_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    target_link_libraries(plasfm_serialized_fixture_test PRIVATE plasfm::plasfm)
    add_test(NAME plasfm_serialized_fixture_test COMMAND plasfm_serialized_fixture_test)
    add_test(NAME plasfm_metashape_alignment_test COMMAND plasfm_serialized_fixture_test --compare-metashape)

    add_executable(plasfm_raw_frame_tracks_test tests/raw_frame_tracks_test.cpp)
    target_link_libraries(plasfm_raw_frame_tracks_test PRIVATE plasfm::plasfm)
    foreach(table IN ITEMS images observations)
        configure_file("tests/data/metashape_alignment/${table}.tsv"
            "raw-frame-input/${table}.tsv" COPYONLY)
    endforeach()
    add_test(NAME plasfm_raw_frame_tracks_test COMMAND plasfm_raw_frame_tracks_test
        "${CMAKE_CURRENT_BINARY_DIR}/raw-frame-input"
        "${CMAKE_CURRENT_BINARY_DIR}/raw-frame-result.tsv")
    set_tests_properties(plasfm_raw_frame_tracks_test PROPERTIES FIXTURES_SETUP raw_frame_reconstruction)
    add_test(NAME plasfm_raw_sim3_test COMMAND plasfm_serialized_fixture_test --compare-raw
        "${CMAKE_CURRENT_BINARY_DIR}/raw-frame-result.tsv")
    set_tests_properties(plasfm_raw_sim3_test PROPERTIES FIXTURES_REQUIRED raw_frame_reconstruction)

    if(PLASFM_WITH_PHOTOS)
        add_executable(plasfm_self_calibration_test tests/self_calibration_test.cpp)
        target_link_libraries(plasfm_self_calibration_test PRIVATE plasfm::photos)
        add_test(NAME plasfm_self_calibration_test COMMAND plasfm_self_calibration_test)
        add_executable(plasfm_photo_tracks_test tests/photo_tracks_test.cpp)
        target_link_libraries(plasfm_photo_tracks_test PRIVATE plasfm::photos PlaMatch::plamatch)
        add_test(NAME plasfm_photo_tracks_test COMMAND plasfm_photo_tracks_test
            "${CMAKE_CURRENT_BINARY_DIR}/photo-cases")
        add_executable(plasfm_photos_test tests/photos_test.cpp tools/photo_export.cpp)
        target_link_libraries(plasfm_photos_test PRIVATE plasfm::photos)
        if(PLASFM_TEST_REQUIRE_GPU)
            add_test(NAME plasfm_photos_guided_gpu COMMAND plasfm_photos_test
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/six_photos" gpu "${CMAKE_CURRENT_BINARY_DIR}/photos-gpu")
            add_test(NAME plasfm_photos_guided_window COMMAND plasfm_photos_test
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/six_photos" window "${CMAKE_CURRENT_BINARY_DIR}/photos-window")
        endif()
        foreach(mode IN ITEMS hct perturbed strict graph)
            add_test(NAME plasfm_photos_${mode} COMMAND plasfm_photos_test
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/six_photos" ${mode} "${CMAKE_CURRENT_BINARY_DIR}/photos-${mode}")
        endforeach()
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME plasfm_photo_diagnostics_test
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/photo_diagnostics_test.py"
                    $<TARGET_FILE:plasfm_photos> "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/six_photos/images")
            execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
                RESULT_VARIABLE _plasfm_numpy OUTPUT_QUIET ERROR_QUIET)
        endif()
        foreach(mode IN ITEMS auto bare masked)
            set(_export "${CMAKE_CURRENT_BINARY_DIR}/photos-${mode}")
            add_test(NAME plasfm_photos_${mode} COMMAND plasfm_photos_test
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/data/six_photos" ${mode} "${_export}")
            set_tests_properties(plasfm_photos_${mode} PROPERTIES FIXTURES_SETUP photos_${mode})
            if(Python3_Interpreter_FOUND AND "${_plasfm_numpy}" STREQUAL "0")
                add_test(NAME plasfm_photos_sim3_${mode}
                    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compare-photos.py"
                            "${_export}" --mode ${mode} --check)
                set_tests_properties(plasfm_photos_sim3_${mode} PROPERTIES FIXTURES_REQUIRED photos_${mode})
            endif()
        endforeach()
        if(Python3_Interpreter_FOUND AND "${_plasfm_numpy}" STREQUAL "0")
            foreach(lens IN ITEMS 424 572 927)
                add_test(NAME plasfm_photos_calibration_${lens}
                    COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/photo_calibration_test.py"
                            $<TARGET_FILE:plasfm_photos> --focal ${lens})
                set_tests_properties(plasfm_photos_calibration_${lens} PROPERTIES
                    ENVIRONMENT "OPENBLAS_NUM_THREADS=1;OMP_NUM_THREADS=1")
            endforeach()
            add_test(NAME plasfm_photo_comparison_test
                COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tests/photo_comparison_test.py"
                        "${CMAKE_CURRENT_BINARY_DIR}/photos-bare")
            set_tests_properties(plasfm_photo_comparison_test PROPERTIES FIXTURES_REQUIRED photos_bare)
        endif()
    endif()

endif()

if(PLASFM_INSTALL)
    if(PLASFM_WITH_PHOTOS)
        install(TARGETS plasfm_photos_lib EXPORT plasfmTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
        install(TARGETS plasfm_photos RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
        install(FILES include/plasfm/photos.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/plasfm)
    endif()
    install(TARGETS plasfm
        EXPORT plasfmTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    )
    install(DIRECTORY include/plasfm DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
            PATTERN "photos.hpp" EXCLUDE
            PATTERN "version.hpp.in" EXCLUDE)
    install(DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated/plasfm"
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/plasfmConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion)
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
