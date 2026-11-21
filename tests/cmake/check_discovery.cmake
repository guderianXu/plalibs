include("${CMAKE_CURRENT_LIST_DIR}/helpers.cmake")

# CMake wraps fatal-error text at its chosen display width, including stderr
# captured from the discovery command. Match the wording across whitespace.
function(contains_diagnostic text fragment)
    string(REGEX REPLACE "[ \t\r\n]+" " " flattened "${text}")
    contains("${flattened}" "${fragment}")
endfunction()

# Create a fresh nested build so backend_b is genuinely absent before filtering.
file(MAKE_DIRECTORY "${work}")
string(RANDOM LENGTH 12 nonce)
set(nested "${work}/${nonce}")
run(0 "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}/discovery" -B "${nested}"
    -G "${generator}" "-DCMAKE_MAKE_PROGRAM=${make_program}" "-DCMAKE_C_COMPILER=${cc}"
    -DCMAKE_BUILD_TYPE=Release "-Dplatest_source=${source}")
run(0 "${CMAKE_COMMAND}" --build "${nested}" --config Release --target backend_a --parallel 1)
run(0 "${ctest}" --test-dir "${nested}" -C Release --parallel 1 -R "^a[.]" --output-on-failure)
contains("${output}" "a.shared.sanity")
excludes("${output}" "b.backend_b.not_built")
run(8 "${ctest}" --test-dir "${nested}" -C Release --parallel 1 -R "^b[.]" --output-on-failure)
contains("${output}" "b.backend_b.not_built")
contains_diagnostic("${output}" "platest executable has not been built")
contains_diagnostic("${output}" "Build target 'backend_b'")

run(0 "${CMAKE_COMMAND}" --build "${nested}" --config Release --target backend_b --parallel 1)
run(0 "${CMAKE_COMMAND}" -E env --unset=PLATEST_DISCOVERY_BACKEND_B_READY
    "${ctest}" --test-dir "${nested}" -C Release --parallel 1 -R "^a[.]" --output-on-failure)
contains("${output}" "a.shared.sanity")
excludes("${output}" "b.backend_b.discovery_failed")
run(8 "${CMAKE_COMMAND}" -E env --unset=PLATEST_DISCOVERY_BACKEND_B_READY
    "${ctest}" --test-dir "${nested}" -C Release --parallel 1 -R "^b[.]" --output-on-failure)
contains("${output}" "b.backend_b.discovery_failed")
contains_diagnostic("${output}" "PLATEST_DISCOVERY_BACKEND_B_READY is missing")
contains_diagnostic("${output}" "set it before running backend B")

run(8 "${CMAKE_COMMAND}" -E env PLATEST_DISCOVERY_BACKEND_B_READY=invalid-list
    "${ctest}" --test-dir "${nested}" -C Release --parallel 1 --output-on-failure)
contains("${output}" "a.shared.sanity")
contains("${output}" "b.backend_b.discovery_failed")
contains_diagnostic("${output}" "identifier-based suite.name")
excludes("${output}" "b.shared.sanity")

run(0 "${CMAKE_COMMAND}" -E env PLATEST_DISCOVERY_BACKEND_B_READY=1
    "${ctest}" --test-dir "${nested}" -C Release --parallel 1 --output-on-failure)
contains("${output}" "a.shared.sanity")
contains("${output}" "b.shared.sanity")
contains("${output}" "Skipped")
excludes("${output}" "not_built")
excludes("${output}" "discovery_failed")
file(GLOB reports "${nested}/junit/shared.sanity-*.xml")
list(LENGTH reports count)
if(NOT count EQUAL 2)
    message(FATAL_ERROR "Expected two distinct XML reports, got ${count}")
endif()
set(passed 0)
set(skipped 0)
foreach(report IN LISTS reports)
    file(READ "${report}" xml)
    if(xml MATCHES "Backend unavailable")
        run(0 "${xml_checker}" "${report}" 1 0 1)
        math(EXPR skipped "${skipped} + 1")
    else()
        run(0 "${xml_checker}" "${report}" 1 0 0)
        math(EXPR passed "${passed} + 1")
    endif()
endforeach()
if(NOT passed EQUAL 1 OR NOT skipped EQUAL 1)
    message(FATAL_ERROR "Expected one passing report and one skipped report")
endif()
file(REMOVE_RECURSE "${nested}")
