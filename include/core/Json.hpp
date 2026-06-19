#pragma once

#include <string>
#include <string_view>
#include <variant>
#include <vector>
#include <unordered_map>
#include <memory>
#include <fstream>
#include <sstream>
#include <cstring>
#include <algorithm>
#include <stdexcept>

namespace oraculo {
namespace json {

struct Value;

using Null    = std::nullptr_t;
using Boolean = bool;
using Integer = int64_t;
using Float   = double;
using String  = std::string;
using Array   = std::vector<Value>;
using Object  = std::unordered_map<std::string, Value>;

struct Value {
    std::variant<Null, Boolean, Integer, Float, String, Array, Object> data{Null{}};

    Value() = default;
    Value(nullptr_t) : data(Null{}) {}
    Value(bool b) : data(b) {}
    Value(int i) : data(static_cast<Integer>(i)) {}
  Value(long i) : data(static_cast<Integer>(i)) {}
  Value(long long i) : data(static_cast<Integer>(i)) {}
    Value(unsigned int i) : data(static_cast<Integer>(i)) {}
    Value(float f) : data(static_cast<Float>(f)) {}
    Value(double f) : data(f) {}
    Value(const char* s) : data(String(s)) {}
    Value(const std::string& s) : data(s) {}
    Value(std::string&& s) : data(std::move(s)) {}
    Value(const Array& a) : data(a) {}
    Value(Array&& a) : data(std::move(a)) {}
    Value(const Object& o) : data(o) {}
    Value(Object&& o) : data(std::move(o)) {}

    bool is_null()    const { return std::holds_alternative<Null>(data); }
    bool is_bool()    const { return std::holds_alternative<Boolean>(data); }
    bool is_int()     const { return std::holds_alternative<Integer>(data); }
    bool is_float()   const { return std::holds_alternative<Float>(data); }
    bool is_string()  const { return std::holds_alternative<String>(data); }
    bool is_array()   const { return std::holds_alternative<Array>(data); }
    bool is_object()  const { return std::holds_alternative<Object>(data); }

    bool as_bool()              const { return std::get<Boolean>(data); }
    Integer as_int()            const { return std::get<Integer>(data); }
    Float as_float()            const { return std::get<Float>(data); }
    const String& as_string()   const { return std::get<String>(data); }
    const Array& as_array()     const { return std::get<Array>(data); }
    const Object& as_object()   const { return std::get<Object>(data); }

    const Value& operator[](const std::string& key) const {
        static const Value null_val;
        if (!is_object()) return null_val;
        const auto& obj = std::get<Object>(data);
        auto it = obj.find(key);
        return it != obj.end() ? it->second : null_val;
    }

    const Value& operator[](size_t idx) const {
        static const Value null_val;
        if (!is_array()) return null_val;
        const auto& arr = std::get<Array>(data);
        return idx < arr.size() ? arr[idx] : null_val;
    }

    size_t size() const {
        if (is_array()) return std::get<Array>(data).size();
        if (is_object()) return std::get<Object>(data).size();
        return 0;
    }

    std::string serialize(int indent = 0) const {
        std::string result;
        serialize_to(result, indent);
        return result;
    }

private:
    void serialize_to(std::string& out, int indent, int depth = 0) const {
        std::string pad(depth * indent, ' ');
        std::string inner_pad((depth + 1) * indent, ' ');
        bool compact = (indent == 0);

        if (is_null()) {
            out += "null";
        } else if (is_bool()) {
            out += as_bool() ? "true" : "false";
        } else if (is_int()) {
            out += std::to_string(as_int());
        } else if (is_float()) {
            out += std::to_string(as_float());
        } else if (is_string()) {
            out += '"';
            for (char c : as_string()) {
                switch (c) {
                    case '"':  out += "\\\""; break;
                    case '\\': out += "\\\\"; break;
                    case '\b': out += "\\b";  break;
                    case '\f': out += "\\f";  break;
                    case '\n': out += "\\n";  break;
                    case '\r': out += "\\r";  break;
                    case '\t': out += "\\t";  break;
                    default:
                        if (static_cast<unsigned char>(c) < 0x20) {
                            char buf[8];
                            snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                            out += buf;
                        } else {
                            out += c;
                        }
                }
            }
            out += '"';
        } else if (is_array()) {
            if (size() == 0) { out += "[]"; return; }
            if (compact) {
                out += "[";
                for (size_t i = 0; i < size(); ++i) {
                    (*this)[i].serialize_to(out, indent, depth + 1);
                    if (i + 1 < size()) out += ",";
                }
                out += "]";
            } else {
                out += "[\n";
                for (size_t i = 0; i < size(); ++i) {
                    out += inner_pad;
                    (*this)[i].serialize_to(out, indent, depth + 1);
                    if (i + 1 < size()) out += ",";
                    out += "\n";
                }
                out += pad + "]";
            }
        } else if (is_object()) {
            if (size() == 0) { out += "{}"; return; }
            if (compact) {
                out += "{";
                bool first = true;
                for (const auto& [key, val] : std::get<Object>(data)) {
                    if (!first) out += ",";
                    first = false;
                    out += '"' + key + '"' + ":";
                    val.serialize_to(out, indent, depth + 1);
                }
                out += "}";
            } else {
                out += "{\n";
                bool first = true;
                for (const auto& [key, val] : std::get<Object>(data)) {
                    if (!first) out += ",\n";
                    first = false;
                    out += inner_pad + '"' + key + '"' + ": ";
                    val.serialize_to(out, indent, depth + 1);
                }
                out += "\n" + pad + "}";
            }
        }
    }
};

namespace detail {

class Parser {
public:
    explicit Parser(std::string_view input) : pos_(input.data()), end_(pos_ + input.size()) {}

    Value parse() {
        skip_ws();
        if (pos_ >= end_) throw std::runtime_error("Unexpected end of input");
        switch (*pos_) {
            case '{': return parse_object();
            case '[': return parse_array();
            case '"': return parse_string();
            case 't': case 'f': return parse_bool();
            case 'n': return parse_null();
            default:  return parse_number();
        }
    }

private:
    const char* pos_;
    const char* end_;

    void skip_ws() {
        while (pos_ < end_) {
            if (*pos_ == ' ' || *pos_ == '\t' || *pos_ == '\n' || *pos_ == '\r') {
                ++pos_;
            } else if (static_cast<unsigned char>(*pos_) == 0xEF && pos_ + 2 < end_
                    && static_cast<unsigned char>(*(pos_+1)) == 0xBB
                    && static_cast<unsigned char>(*(pos_+2)) == 0xBF) {
                pos_ += 3; // skip UTF-8 BOM
            } else {
                break;
            }
        }
    }

    void expect(char c) {
        skip_ws();
        if (pos_ >= end_ || *pos_ != c)
            throw std::runtime_error(std::string("Expected '") + c + "'");
        ++pos_;
    }

    Value parse_object() {
        expect('{');
        Object obj;
        skip_ws();
        if (pos_ < end_ && *pos_ == '}') { ++pos_; return obj; }
        while (true) {
            skip_ws();
            auto key = parse_string();
            expect(':');
            obj[key.as_string()] = parse();
            skip_ws();
            if (pos_ < end_ && *pos_ == '}') { ++pos_; break; }
            expect(',');
        }
        return obj;
    }

    Value parse_array() {
        expect('[');
        Array arr;
        skip_ws();
        if (pos_ < end_ && *pos_ == ']') { ++pos_; return arr; }
        while (true) {
            arr.push_back(parse());
            skip_ws();
            if (pos_ < end_ && *pos_ == ']') { ++pos_; break; }
            expect(',');
        }
        return arr;
    }

    Value parse_string() {
        expect('"');
        std::string s;
        while (pos_ < end_ && *pos_ != '"') {
            if (*pos_ == '\\') {
                ++pos_;
                if (pos_ >= end_) break;
                switch (*pos_) {
                    case '"': s += '"'; break;
                    case '\\': s += '\\'; break;
                    case '/': s += '/'; break;
                    case 'b': s += '\b'; break;
                    case 'f': s += '\f'; break;
                    case 'n': s += '\n'; break;
                    case 'r': s += '\r'; break;
                    case 't': s += '\t'; break;
                    case 'u': { /* skip unicode for now */ s += '?'; break; }
                    default: s += *pos_; break;
                }
            } else {
                s += *pos_;
            }
            ++pos_;
        }
        if (pos_ >= end_) throw std::runtime_error("Unterminated string");
        ++pos_; // skip closing quote
        return s;
    }

    Value parse_number() {
        const char* start = pos_;
        if (*pos_ == '-') ++pos_;
        while (pos_ < end_ && *pos_ >= '0' && *pos_ <= '9') ++pos_;
        bool is_float = false;
        if (pos_ < end_ && *pos_ == '.') { is_float = true; ++pos_;
            while (pos_ < end_ && *pos_ >= '0' && *pos_ <= '9') ++pos_; }
        if (pos_ < end_ && (*pos_ == 'e' || *pos_ == 'E')) { is_float = true; ++pos_;
            if (pos_ < end_ && (*pos_ == '+' || *pos_ == '-')) ++pos_;
            while (pos_ < end_ && *pos_ >= '0' && *pos_ <= '9') ++pos_; }
        std::string num_str(start, pos_ - start);
        if (is_float) return std::stod(num_str);
        return static_cast<Integer>(std::stoll(num_str));
    }

    Value parse_bool() {
        if (std::strncmp(pos_, "true", 4) == 0) { pos_ += 4; return true; }
        if (std::strncmp(pos_, "false", 5) == 0) { pos_ += 5; return false; }
        throw std::runtime_error("Invalid boolean");
    }

    Value parse_null() {
        if (std::strncmp(pos_, "null", 4) == 0) { pos_ += 4; return nullptr; }
        throw std::runtime_error("Invalid null");
    }
};

} // namespace detail

inline Value parse(std::string_view input) {
    detail::Parser parser(input);
    return parser.parse();
}

inline Value parse_file(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open())
        return Value{};
    std::stringstream ss;
    ss << file.rdbuf();
    return parse(ss.str());
}

} // namespace json
} // namespace oraculo
