#include "../src/report_xml.hpp"
#include <fstream>
#include <iostream>
#include <iterator>

namespace {
using namespace platest_xml;
std::size_t number(const Node &node, const char *key) {
    const std::string &value = node.attributes.at(key);
    require(!value.empty() && value.find_first_not_of("0123456789") == std::string::npos, "Invalid XML count");
    return static_cast<std::size_t>(std::stoull(value));
}
void validate(const std::string &text, std::size_t tests, std::size_t failed, std::size_t skipped) {
    const Node root = Parser(text).parse();
    require(root.name == "testsuites" && root.children.size() == 1, "Expected one JUnit suite");
    const Node &suite = root.children.front();
    require(suite.name == "testsuite", "Expected testsuite");
    std::size_t actual_failed = 0, actual_skipped = 0;
    for (const Node &test : suite.children) {
        require(test.name == "testcase", "Expected testcase");
        require(test.attributes.count("name") && test.attributes.count("classname"), "Missing case identity");
        bool failure = false, skip = false;
        for (const Node &event : test.children) {
            require(event.children.empty(), "Nested JUnit event");
            if (event.name == "failure") failure = true;
            else if (event.name == "skipped") { require(!skip, "Duplicate skip"); skip = true; }
            else throw std::runtime_error("Unexpected JUnit event");
        }
        require(!failure || !skip, "Case cannot both fail and skip");
        actual_failed += failure;
        actual_skipped += skip;
    }
    require(suite.children.size() == tests && actual_failed == failed && actual_skipped == skipped, "Incorrect case totals");
    for (const Node *node : {&root, &suite}) {
        require(number(*node, "tests") == tests && number(*node, "failures") == failed &&
                number(*node, "skipped") == skipped, "Incorrect reported totals");
    }
}
void self_test() {
    const std::string valid = "<testsuites tests=\"1\" failures=\"0\" skipped=\"1\"><testsuite tests=\"1\" failures=\"0\" skipped=\"1\"><testcase name=\"x\" classname=\"s\"><skipped message=\"&lt;&amp;&quot;&apos;&gt;\"/></testcase></testsuite></testsuites>";
    validate(valid, 1, 0, 1);
    const Node decoded = Parser(valid).parse();
    require(decoded.children[0].children[0].children[0].attributes.at("message") == "<&\"'>",
            "Entity decoding failed");
    std::vector<std::string> bad{valid + "junk", valid.substr(0, valid.size() - 1), "<a><b></a>"};
    std::string entity = valid;
    entity.replace(entity.find("&amp;"), 5, "&wrong;");
    bad.push_back(entity);
    std::string invalid_utf8 = valid;
    invalid_utf8.insert(invalid_utf8.find("&lt;"), 1, static_cast<char>(0xff));
    bad.push_back(invalid_utf8);
    std::string control = valid;
    control.insert(control.find("&lt;"), 1, '\x01');
    bad.push_back(control);
    for (const std::string &text : bad) {
        bool rejected = false;
        try { validate(text, 1, 0, 1); } catch (const std::exception &) { rejected = true; }
        require(rejected, "Validator accepted malformed XML");
    }
    bool rejected = false;
    try { validate(valid, 2, 0, 1); } catch (const std::exception &) { rejected = true; }
    require(rejected, "Validator accepted incorrect totals");
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        require(argc == 5, "Usage: check_xml FILE TESTS FAILED SKIPPED");
        std::ifstream file(argv[1], std::ios::binary);
        require(static_cast<bool>(file), "Cannot open XML report");
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        validate(text, std::stoull(argv[2]), std::stoull(argv[3]), std::stoull(argv[4]));
        return 0;
    } catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
}
