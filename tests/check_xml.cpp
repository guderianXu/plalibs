// Dependency-free validator for platest's JUnit dialect. Not a general XML library.
#include <cctype>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Node {
    std::string name, text;
    std::map<std::string, std::string> attributes;
    std::vector<Node> children;
};
void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}
class Parser {
    const std::string &input;
    std::size_t offset = 0;
    void validate_encoding() const {
        for (std::size_t i = 0; i < input.size();) {
            const unsigned char lead = static_cast<unsigned char>(input[i++]);
            unsigned code = lead, remaining = 0, minimum = 0;
            if (lead >= 0xc2 && lead <= 0xdf) { code = lead & 0x1f; remaining = 1; minimum = 0x80; }
            else if (lead >= 0xe0 && lead <= 0xef) { code = lead & 0x0f; remaining = 2; minimum = 0x800; }
            else if (lead >= 0xf0 && lead <= 0xf4) { code = lead & 7; remaining = 3; minimum = 0x10000; }
            else require(lead < 0x80, "Invalid UTF-8 leading byte");
            while (remaining--) {
                require(i < input.size(), "Truncated UTF-8 sequence");
                const unsigned char byte = static_cast<unsigned char>(input[i++]);
                require((byte & 0xc0) == 0x80, "Invalid UTF-8 continuation byte");
                code = (code << 6) | (byte & 0x3f);
            }
            require(code >= minimum && code <= 0x10ffff && !(code >= 0xd800 && code <= 0xdfff),
                    "Invalid UTF-8 code point");
            require(code == 9 || code == 10 || code == 13 ||
                    (code >= 0x20 && code <= 0xd7ff) || (code >= 0xe000 && code <= 0xfffd) ||
                    (code >= 0x10000 && code <= 0x10ffff), "Invalid XML character");
        }
    }
    void space() { while (offset < input.size() && std::isspace(static_cast<unsigned char>(input[offset]))) ++offset; }
    bool take(const std::string &token) {
        if (input.compare(offset, token.size(), token)) return false;
        offset += token.size();
        return true;
    }
    std::string name() {
        const std::size_t start = offset;
        while (offset < input.size() && (std::isalnum(static_cast<unsigned char>(input[offset])) ||
               input[offset] == '_' || input[offset] == '-' || input[offset] == ':')) ++offset;
        require(offset > start, "Expected XML name");
        return input.substr(start, offset - start);
    }
    std::string value(char end) {
        std::string result;
        while (offset < input.size() && input[offset] != end) {
            const unsigned char c = static_cast<unsigned char>(input[offset++]);
            require(c >= 32 || c == '\n' || c == '\r' || c == '\t', "Invalid XML control byte");
            if (c == '&') {
                const std::size_t close = input.find(';', offset);
                require(close != std::string::npos, "Unterminated XML entity");
                const std::string entity = input.substr(offset, close - offset);
                if (entity == "amp") result += '&';
                else if (entity == "lt") result += '<';
                else if (entity == "gt") result += '>';
                else if (entity == "quot") result += '"';
                else if (entity == "apos") result += '\'';
                else throw std::runtime_error("Unsupported or invalid XML entity");
                offset = close + 1;
            } else {
                require(c != '<', "Unescaped '<' in XML value");
                result += static_cast<char>(c);
            }
        }
        require(offset < input.size(), "Truncated XML value");
        return result;
    }
    Node node(unsigned depth) {
        require(depth < 16 && take("<"), "Invalid XML nesting");
        Node result;
        result.name = name();
        while (true) {
            const std::size_t before_space = offset;
            space();
            if (take("/>")) return result;
            if (take(">")) break;
            require(offset > before_space, "Missing attribute separator");
            const std::string key = name();
            space();
            require(take("="), "Expected attribute '='");
            space();
            require(offset < input.size() && (input[offset] == '"' || input[offset] == '\''), "Expected quote");
            const char quote = input[offset++];
            const std::string attribute = value(quote);
            ++offset;
            require(result.attributes.emplace(key, attribute).second, "Duplicate XML attribute");
        }
        while (true) {
            if (take("</")) {
                require(name() == result.name, "Mismatched XML closing tag");
                space();
                require(take(">"), "Invalid XML closing tag");
                return result;
            }
            require(offset < input.size(), "Unclosed XML element");
            if (input[offset] == '<') result.children.push_back(node(depth + 1));
            else result.text += value('<');
        }
    }
public:
    explicit Parser(const std::string &text) : input(text) {}
    Node parse() {
        validate_encoding();
        space();
        if (take("<?xml")) {
            const std::size_t end = input.find("?>", offset);
            require(end != std::string::npos, "Invalid XML declaration");
            offset = end + 2;
            space();
        }
        Node root = node(0);
        space();
        require(offset == input.size(), "Trailing XML data");
        return root;
    }
};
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
