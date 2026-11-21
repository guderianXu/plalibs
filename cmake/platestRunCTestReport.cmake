# Keep the CTest result even when the tests fail and a report can be rendered.
file(REMOVE "${build}/ctest-results.xml" "${build}/ctest-results.html")
set(config_args)
if(config)
    list(APPEND config_args -C "${config}")
endif()
execute_process(COMMAND "${ctest}" ${config_args} --parallel 1 --output-on-failure
    --output-junit "${build}/ctest-results.xml"
    WORKING_DIRECTORY "${build}" RESULT_VARIABLE test_status)
if(NOT EXISTS "${build}/ctest-results.xml")
    message(FATAL_ERROR "CTest did not produce JUnit results (${test_status})")
endif()
execute_process(COMMAND "${renderer}" "${build}/ctest-results.xml" "${build}/ctest-results.html" "${title}"
    RESULT_VARIABLE report_status)
if(NOT report_status STREQUAL "0")
    message(FATAL_ERROR "Could not generate the CTest HTML report")
endif()
message(STATUS "HTML report: ${build}/ctest-results.html")
if(NOT test_status STREQUAL "0")
    message(FATAL_ERROR "CTest failed (${test_status})")
endif()
