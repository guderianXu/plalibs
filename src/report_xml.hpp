#ifndef PLATEST_REPORT_XML_HPP
#define PLATEST_REPORT_XML_HPP

// Parser for the JUnit subset produced by platest and CTest.
#include <cctype>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace platest_xml {
struct Node {
    std::string name, text;
    std::map<std::string, std::string> attributes;
    std::vector<Node> children;
};
inline void require(bool condition, const std::string &message) {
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
} // namespace platest_xml

#endif
