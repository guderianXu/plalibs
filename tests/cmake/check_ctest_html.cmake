include("${CMAKE_CURRENT_LIST_DIR}/helpers.cmake")
file(MAKE_DIRECTORY "${work}")
set(junit "${work}/ctest.xml")
set(report "${work}/ctest.html")
# CTest labels missing executables and failed fixture dependencies as skipped
# in JUnit, even though CTest itself counts both as failures.
file(WRITE "${junit}" [=[
<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="(empty)" tests="8" failures="2" skipped="3" disabled="1" time="0">
  <testcase name="suite.pass" classname="suite.pass" time="0.012" status="run"><system-out>hide passing output</system-out></testcase>
  <testcase name="suite.skip" status="notrun"><skipped message="SKIP_RETURN_CODE=77"/></testcase>
  <testcase name="suite.disabled" status="disabled"><system-out>Disabled</system-out></testcase>
  <testcase name="probe.timeout" status="fail" time="1"><failure message="Timeout"/></testcase>
  <testcase name="probe.crash" status="fail"><failure message="SEGFAULT"/><system-out>&lt;trace&gt;</system-out></testcase>
  <testcase name="suite.missing" status="notrun"><skipped message="Unable to find executable"/></testcase>
  <testcase name="suite.fixture" status="notrun"><skipped message="Fixture dependency failed"/></testcase>
  <testcase name="other.pass" classname="other.pass" status="run"/>
</testsuite>
]=])
run(0 "${renderer}" "${junit}" "${report}" "Local <&> tests")
file(READ "${report}" page)
contains("${page}" "<h1>Local &lt;&amp;&gt; tests</h1>")
check_metric("${page}" Total 8)
check_metric("${page}" Passed 2)
check_metric("${page}" Failed 4)
check_metric("${page}" Skipped 1)
check_metric("${page}" "Not run" 1)
contains("${page}" "&lt; 1 s")
check_failure_kind("${page}" probe.timeout Timeout)
check_failure_kind("${page}" probe.crash Crash)
contains("${page}" "<p class=\"preview\">SEGFAULT</p>")
count_text("${page}" "&lt;trace&gt;" 1)
check_failure_kind("${page}" suite.missing "Could not run")
contains("${page}" "Unable to find executable</p></div><span class=\"case-time\">&mdash;</span>")
contains("${page}" "Fixture dependency failed</p>")
contains("${page}" "<span class=\"case-name\">suite.disabled</span><span class=\"case-status\">Not run</span>")
check_suite_counts("${page}" suite 5 1 2 1)
check_suite_counts("${page}" probe 2 0 2 0)
contains("${page}" "1 skipped &middot; 1 not run")
check_suite_counts("${page}" other 1 1 0 0)
excludes("${page}" "hide passing output")
count_text("${page}" "suite.pass" 1)
check_failure_link("${page}" probe.timeout probe.timeout 1)
check_failure_link("${page}" probe.crash probe.crash 2)
string(FIND "${page}" "<span class=\"suite-name\">probe</span>" probe_start)
string(SUBSTRING "${page}" ${probe_start} -1 remaining)
string(FIND "${remaining}" "</details>" probe_end)
if(probe_end LESS 0)
    message(FATAL_ERROR "Missing end of probe suite")
endif()
string(SUBSTRING "${remaining}" 0 ${probe_end} probe)
count_text("${probe}" "class=\"case-status\">Failed" 2)
contains("${probe}" "<a href=\"#failure-1\">probe.timeout</a>")
contains("${probe}" "<a href=\"#failure-2\">probe.crash</a>")
string(FIND "${page}" "<h2>Failures</h2>" failures)
string(FIND "${page}" "<h2>Suites</h2>" suites)
if(failures EQUAL -1 OR suites EQUAL -1 OR failures GREATER suites)
    message(FATAL_ERROR "Failures must appear before other suites")
endif()
file(WRITE "${junit}" "<testsuite tests=\"1\"></testsuite>")
run(2 "${renderer}" "${junit}" "${report}")
contains("${error}" "JUnit case count does not match")
