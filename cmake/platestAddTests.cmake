# Executed by CTest. The generated configuration supplies the pt_* variables.
if(NOT EXISTS "${pt_executable}")
    message(FATAL_ERROR "platest executable has not been built: ${pt_executable}")
endif()
execute_process(COMMAND ${pt_emulator} "${pt_executable}" --pt_list_tests ${pt_extra_args}
    WORKING_DIRECTORY "${pt_working_dir}"
    TIMEOUT "${pt_discovery_timeout}"
    RESULT_VARIABLE discovery_result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT discovery_result STREQUAL "0")
    message(FATAL_ERROR "platest discovery failed (${discovery_result}): ${error}\n${output}")
endif()
string(REPLACE "\r\n" "\n" output "${output}")
string(STRIP "${output}" output)
if(output STREQUAL "")
    message(FATAL_ERROR "platest discovery found no tests")
endif()
string(REPLACE "\n" ";" discovered_tests "${output}")
if(pt_xml_dir)
    file(MAKE_DIRECTORY "${pt_xml_dir}")
endif()
foreach(test IN LISTS discovered_tests)
    # Exact glob filters are safe for identifiers emitted by PT_TEST/PT_TEST_F.
    if(NOT test MATCHES "^[A-Za-z_][A-Za-z0-9_]*[.][A-Za-z_][A-Za-z0-9_]*$")
        message(FATAL_ERROR "platest discovery requires identifier-based suite.name: ${test}")
    endif()
    set(arguments "--pt_filter=${test}" ${pt_extra_args})
    if(pt_xml_dir)
        list(APPEND arguments "--pt_junit=${pt_xml_dir}/${test}.xml")
    endif()
    add_test("${pt_prefix}${test}" ${pt_emulator} "${pt_executable}" ${arguments})
    set_tests_properties("${pt_prefix}${test}" PROPERTIES
        WORKING_DIRECTORY "${pt_working_dir}"
        SKIP_REGULAR_EXPRESSION "1 tests, 0 passed, 0 failed, 1 skipped"
        ${pt_properties})
endforeach()
