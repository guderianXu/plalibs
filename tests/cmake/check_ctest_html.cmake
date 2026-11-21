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
  <testcase name="suite.timeout" status="fail" time="1"><failure message="Timeout"/></testcase>
  <testcase name="suite.crash" status="fail"><failure message="SEGFAULT"/><system-out>&lt;trace&gt;</system-out></testcase>
  <testcase name="suite.missing" status="notrun"><skipped message="Unable to find executable"/></testcase>
  <testcase name="suite.fixture" status="notrun"><skipped message="Fixture dependency failed"/></testcase>
  <testcase name="other.pass" classname="other.pass" status="run"/>
</testsuite>
]=])
run(0 "${renderer}" "${junit}" "${report}" "Local <&> tests")
file(READ "${report}" page)
contains("${page}" "<h1>Local &lt;&amp;&gt; tests</h1>")
contains("${page}" "<span>8 tests</span><span>2 passed</span><span>4 failed</span><span>1 skipped</span><span>1 not run</span>")
contains("${page}" "&lt; 1 s")
contains("${page}" "<h3>suite.timeout</h3><p class=\"preview\">Timeout</p><span")
contains("${page}" "<h3>suite.crash</h3><p class=\"preview\">SEGFAULT</p>")
contains("${page}" "&lt;trace&gt;")
contains("${page}" "<h3>suite.missing</h3><p class=\"preview\">Unable to find executable</p>")
contains("${page}" "Unable to find executable</p><span class=\"case-time\">&mdash;</span>")
contains("${page}" "<h3>suite.fixture</h3><p class=\"preview\">Fixture dependency failed</p>")
contains("${page}" "<span class=\"case-name\">suite.disabled</span><span class=\"case-status\">Not run</span>")
contains("${page}" "<details class=\"suite\"><summary>suite</summary>")
excludes("${page}" "hide passing output")
count_text("${page}" "suite.pass" 1)
count_text("${page}" "suite.crash" 1)
string(FIND "${page}" "<h2>Failures</h2>" failures)
string(FIND "${page}" "<h2>Suites</h2>" suites)
if(failures GREATER suites)
    message(FATAL_ERROR "Failures must appear before other suites")
endif()
file(WRITE "${junit}" "<testsuite tests=\"1\"></testsuite>")
run(2 "${renderer}" "${junit}" "${report}")
contains("${error}" "JUnit case count does not match")
