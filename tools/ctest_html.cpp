#include "../src/report_html.h"
#include "../src/report_xml.hpp"
#include "../src/windows_args.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <locale>
#include <sstream>

using platest_xml::Node;
using platest_xml::Parser;
using platest_xml::require;

namespace {
std::string attribute(const Node &node, const char *name) {
    const auto found = node.attributes.find(name);
    return found == node.attributes.end() ? "" : found->second;
}

double duration(const Node &node) {
    std::istringstream value(attribute(node, "time"));
    value.imbue(std::locale::classic());
    double seconds;
    if (!(value >> seconds) || !(value >> std::ws).eof() ||
        !std::isfinite(seconds) || seconds < 0 || !std::isfinite(seconds * 1000)) return -1;
    return seconds * 1000;
}

struct Case {
    std::string name, suite, reason, output;
    const char *failure_kind = nullptr;
    pt_html_status status = PT_HTML_PASSED;
    double ms = -1;
};

std::string diagnostic_line(const std::string &output, const std::string &marker) {
    const auto start = output.find(marker);
    if (start == std::string::npos) return "";
    const auto first = start + marker.size();
    const auto end = output.find_first_of("\r\n", first);
    return output.substr(first, end - first);
}

void describe_failure(Case &test, const std::string &status) {
    test.status = PT_HTML_FAILED;
    test.failure_kind = "Failed";
    if (status == "notrun") {
        test.failure_kind = "Could not run";
    } else if (test.reason == "Timeout") {
        test.failure_kind = "Timeout";
        test.reason.clear();
    } else if (test.reason == "SEGFAULT" || test.reason == "ILLEGAL" ||
               test.reason == "INTERRUPT" || test.reason == "NUMERICAL" ||
               test.reason == "OTHER_FAULT" || test.reason == "Child aborted") {
        test.failure_kind = "Crash";
    } else if (test.reason.empty() || test.reason == "Failed" || test.reason == "assertion failed") {
        const auto diagnostic = diagnostic_line(test.output, ": failure: ");
        if (!diagnostic.empty() || test.reason == "assertion failed") test.failure_kind = "Assertion failure";
        test.reason = diagnostic;
    }
    if (test.reason.empty()) {
        const auto first = test.output.find_first_not_of(" \t\r\n");
        const auto end = test.output.find_first_of("\r\n", first);
        if (first != std::string::npos) test.reason = test.output.substr(first, end - first);
    }
}

Case read_case(const Node &node, const std::string &suite_name) {
    Case test;
    test.name = attribute(node, "name");
    require(!test.name.empty(), "Test case is missing its name");
    test.suite = attribute(node, "classname");
    if (test.suite.empty() || test.suite == test.name) {
        const auto dot = test.name.rfind('.');
        test.suite = dot == std::string::npos ? suite_name : test.name.substr(0, dot);
    }
    if (test.suite.empty() || test.suite == "(empty)") test.suite = "CTest";
    test.ms = duration(node);
    const auto status = attribute(node, "status");
    if (status == "notrun" || status == "disabled") test.status = PT_HTML_NOT_RUN;
    if (status == "disabled") test.reason = "Disabled";

    bool failure = status == "fail", skipped = false;
    std::string skip_reason;
    for (const Node &child : node.children) {
        if (child.name == "failure" || child.name == "error") {
            failure = true;
            test.reason = attribute(child, "message");
            if (!child.text.empty()) test.output += child.text + "\n";
        } else if (child.name == "skipped") {
            skipped = true;
            skip_reason = attribute(child, "message");
        } else if (child.name == "system-out" || child.name == "system-err") {
            if (!child.text.empty()) test.output += child.text + "\n";
        }
    }
    // CTest also uses <skipped> for tests it could not start.
    if (!failure && status == "notrun" && skip_reason.compare(0, 17, "SKIP_RETURN_CODE=") != 0 &&
        skip_reason != "SKIP_REGULAR_EXPRESSION_MATCHED") {
        failure = true;
        test.reason = skip_reason.empty() ? "Could not run test" : skip_reason;
    }
    if (status == "disabled" || (status == "notrun" && failure)) test.ms = -1;
    if (failure) {
        describe_failure(test, status);
    } else if (skipped && status != "disabled") {
        test.status = PT_HTML_SKIPPED;
        const auto reason = diagnostic_line(test.output, ": skip: ");
        test.reason = reason.empty() ? skip_reason : reason;
    } else {
        require(status.empty() || status == "run" || status == "notrun" || status == "disabled",
                "Unsupported CTest status: " + status);
    }
    return test;
}

void add_suite(const Node &suite, std::vector<Case> &cases) {
    require(suite.name == "testsuite", "Expected a JUnit testsuite");
    const auto name = attribute(suite, "name");
    for (const Node &child : suite.children) {
        if (child.name == "testcase") cases.push_back(read_case(child, name));
    }
    const auto expected = attribute(suite, "tests");
    if (!expected.empty()) {
        const auto count = std::count_if(suite.children.begin(), suite.children.end(),
            [](const Node &child) { return child.name == "testcase"; });
        require(expected == std::to_string(count), "JUnit case count does not match its suite");
    }
}

void render(const Node &root, const char *path, const char *title) {
    std::vector<Case> cases;
    if (root.name == "testsuite") add_suite(root, cases);
    else {
        require(root.name == "testsuites", "Expected a JUnit testsuite or testsuites document");
        for (const Node &suite : root.children) add_suite(suite, cases);
    }
    std::stable_sort(cases.begin(), cases.end(), [](const Case &a, const Case &b) {
        return a.suite < b.suite;
    });
    const auto time = attribute(root, "timestamp");
    pt_html_summary summary{};
    summary.title = title;
    summary.origin = "CTest";
    summary.timestamp = time.c_str();
    summary.duration_ms = duration(root);
    summary.coarse_duration = 1;
    pt_html_report report{};
    require(pt_html_open(&report) != 0, "Could not open report temporary files");
    for (const Case &test : cases) {
        if (test.status == PT_HTML_FAILED) {
            ++summary.failed;
            pt_html_failure_begin(&report, nullptr, test.name.c_str(), test.failure_kind,
                                  test.reason.c_str(), !test.output.empty());
            if (!test.output.empty()) {
                fputs("<pre>", report.failures);
                escape_markup(report.failures, test.output.c_str());
                fputs("</pre>", report.failures);
            }
            pt_html_failure_end(&report, test.ms);
        } else if (test.status == PT_HTML_PASSED) ++summary.passed;
        else if (test.status == PT_HTML_SKIPPED) ++summary.skipped;
        else ++summary.not_run;
        pt_html_case(&report, test.suite.c_str(), test.name.c_str(), test.status,
                     test.status == PT_HTML_FAILED ? nullptr : test.reason.c_str(), test.ms);
    }
    const bool written = pt_html_write(&report, path, &summary) != 0;
    require(pt_html_close(&report) && written, "Could not write HTML report");
}
} // namespace

static int convert(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: platest_ctest_html INPUT.xml OUTPUT.html [TITLE]\n";
        return 2;
    }
    try {
        require(pt_compare_paths(argv[1], argv[2]) == PT_PATH_DISTINCT,
                "Input and output must be different files");
        std::unique_ptr<FILE, int (*)(FILE *)> file(pt_open_path(argv[1], "rb"), fclose);
        require(static_cast<bool>(file), "Could not open CTest JUnit report");
        std::string text;
        char buffer[4096];
        size_t count;
        while ((count = fread(buffer, 1, sizeof(buffer), file.get())) != 0) text.append(buffer, count);
        require(!ferror(file.get()), "Could not read CTest JUnit report");
        file.reset();
        render(Parser(text).parse(), argv[2], argc == 4 ? argv[3] : "CTest results");
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "platest_ctest_html: " << error.what() << '\n';
        return 2;
    }
}

int main(int argc, char **argv) {
#ifdef _WIN32
    (void)argc;
    (void)argv;
    return pt_windows_main(convert);
#else
    return convert(argc, argv);
#endif
}
