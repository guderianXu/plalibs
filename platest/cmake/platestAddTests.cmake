# Executed by CTest. The generated configuration supplies the pt_* variables.
if(DEFINED pt_missing_executable)
    message(FATAL_ERROR
        "platest executable has not been built: ${pt_missing_executable}. Build target '${pt_missing_target}'.")
endif()
if(DEFINED pt_discovery_failure)
    message(FATAL_ERROR
        "platest discovery failed for target '${pt_failed_target}': ${pt_discovery_failure}")
endif()

# CTest reads every include before applying its filters. Register a failure
# under the target prefix so a targeted run can select or exclude it normally.
function(pt_add_discovery_failure detail)
    string(SUBSTRING "${detail}" 0 4096 detail)
    add_test("${pt_prefix}${pt_target}.discovery_failed" "${pt_cmake}"
        "-Dpt_failed_target=${pt_target}" "-Dpt_discovery_failure=${detail}"
        -P "${CMAKE_CURRENT_LIST_FILE}")
endfunction()

if(NOT EXISTS "${pt_executable}")
    # Discovery runs before -R/-E filtering. Defer this error to a test
    # so missing targets outside the filter do not abort the entire run.
    add_test("${pt_prefix}${pt_target}.not_built" "${pt_cmake}"
        "-Dpt_missing_executable=${pt_executable}" "-Dpt_missing_target=${pt_target}"
        -P "${CMAKE_CURRENT_LIST_FILE}")
    return()
endif()
execute_process(COMMAND ${pt_emulator} "${pt_executable}" --pt_list_tests ${pt_extra_args}
    WORKING_DIRECTORY "${pt_working_dir}"
    TIMEOUT "${pt_discovery_timeout}"
    RESULT_VARIABLE discovery_result OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT discovery_result STREQUAL "0")
    pt_add_discovery_failure("listing returned ${discovery_result}\n${error}\n${output}")
    return()
endif()
string(REPLACE "\r\n" "\n" output "${output}")
string(STRIP "${output}" output)
if(output STREQUAL "")
    pt_add_discovery_failure("listing returned no tests")
    return()
endif()
string(FIND "${output}" ";" list_separator)
if(NOT list_separator EQUAL -1)
    pt_add_discovery_failure("listing requires one identifier-based suite.name per line")
    return()
endif()
string(REPLACE "\n" ";" discovered_tests "${output}")
# Validate the entire list before registering tests. An invalid or incomplete
# listing must not leave a subset that could pass on a targeted run.
foreach(test IN LISTS discovered_tests)
    # Exact glob filters are safe for identifiers emitted by PT_TEST/PT_TEST_F.
    if(NOT test MATCHES "^[A-Za-z_][A-Za-z0-9_]*[.][A-Za-z_][A-Za-z0-9_]*$")
        pt_add_discovery_failure("listing requires identifier-based suite.name: ${test}")
        return()
    endif()
endforeach()
list(LENGTH discovered_tests listed_count)
list(REMOVE_DUPLICATES discovered_tests)
list(LENGTH discovered_tests unique_count)
if(NOT listed_count EQUAL unique_count)
    pt_add_discovery_failure("listing contains duplicate test names")
    return()
endif()
if(pt_xml_dir)
    file(MAKE_DIRECTORY "${pt_xml_dir}")
endif()
foreach(test IN LISTS discovered_tests)
    set(arguments "--pt_filter=${test}" --pt_ctest ${pt_extra_args})
    if(pt_xml_dir)
        string(SHA256 report_id "${pt_report_namespace}\n${pt_prefix}\n${test}")
        string(SUBSTRING "${report_id}" 0 16 report_id)
        list(APPEND arguments "--pt_junit=${pt_xml_dir}/${test}-${report_id}.xml")
    endif()
    add_test("${pt_prefix}${test}" ${pt_emulator} "${pt_executable}" ${arguments})
    set_tests_properties("${pt_prefix}${test}" PROPERTIES
        WORKING_DIRECTORY "${pt_working_dir}"
        SKIP_RETURN_CODE 77
        ${pt_properties})
endforeach()
