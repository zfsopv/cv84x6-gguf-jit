#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <string_view>

namespace cv84x6::sim::detail {

// The simulator has two small JSON schemas: numeric profile overrides and
// a report with one level of named sections. Keep both bounded and independent
// of the optional upstream checkout. Never search for keys inside strings.
constexpr size_t kMaxJsonBytes = 1u << 20;

inline bool read_json_file(const std::string& path, std::string& text) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto size = file.tellg();
    if (size <= 0 || size > static_cast<std::streamoff>(kMaxJsonBytes)) return false;
    file.seekg(0);
    text.resize(static_cast<size_t>(size));
    return static_cast<bool>(file.read(text.data(), size));
}

inline bool parse_u64(std::string_view s, uint64_t& n) {
    if (s.empty()) return false;
    const auto end = s.data() + s.size();
    const auto r = std::from_chars(s.data(), end, n);
    return r.ec == std::errc() && r.ptr == end;
}

struct JsonValue {
    enum Kind { Object, Number, Boolean, String } kind = Object;
    std::map<std::string, JsonValue> fields;
    std::string value;
    double number = 0;

    bool get(double& n) const {
        if (kind != Number || number < 0) return false;
        n = number;
        return true;
    }
    bool get(uint64_t& n) const { return kind == Number && parse_u64(value, n); }
    bool get(bool& b) const {
        if (kind != Boolean) return false;
        b = value == "true";
        return true;
    }
    bool get(std::string& s) const {
        if (kind != String) return false;
        s = value;
        return true;
    }
};

class JsonReader {
    std::string_view input_;

    void space() {
        const auto p = input_.find_first_not_of(" \t\r\n");
        input_.remove_prefix(p == input_.npos ? input_.size() : p);
    }
    bool take(char ch) {
        if (input_.empty() || input_.front() != ch) return false;
        input_.remove_prefix(1);
        return true;
    }
    bool string(std::string& s) {
        if (!take('"')) return false;
        while (!input_.empty()) {
            if (take('"')) return true;
            if (take('\\')) {
                if (input_.empty()) return false;
                if (take('u')) {
                    if (input_.size() < 4) return false;
                    uint32_t code = 0;
                    const auto r = std::from_chars(input_.data(), input_.data() + 4, code, 16);
                    // Numeric keys and the control escapes emitted by to_json
                    // are ASCII. Other names are written directly in UTF-8.
                    if (r.ec != std::errc() || r.ptr != input_.data() + 4 || code > 127) return false;
                    input_.remove_prefix(4);
                    s += static_cast<char>(code);
                    continue;
                }
                const auto i = std::string_view("\"\\/bfnrt").find(input_.front());
                if (i == input_.npos) return false;
                s += "\"\\/\b\f\n\r\t"[i];
            } else {
                if (static_cast<unsigned char>(input_.front()) < 32) return false;
                s += input_.front();
            }
            input_.remove_prefix(1);
        }
        return false;
    }
    bool digits() {
        const auto n = input_.size();
        while (!input_.empty() && input_.front() >= '0' && input_.front() <= '9') input_.remove_prefix(1);
        return n != input_.size();
    }
    bool scalar(JsonValue& v) {
        if (input_.empty()) return false;
        if (input_.front() == '"') {
            v.kind = JsonValue::String;
            return string(v.value);
        }
        for (std::string_view word : {"true", "false"}) {
            if (input_.substr(0, word.size()) == word) {
                v.kind = JsonValue::Boolean;
                v.value = word;
                input_.remove_prefix(word.size());
                return true;
            }
        }
        const auto start = input_;
        take('-');
        if (!take('0') && !digits()) return false;
        if (take('.') && !digits()) return false;
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            if (!digits()) return false;
        }
        v.kind = JsonValue::Number;
        v.value = start.substr(0, start.size() - input_.size());
        const auto end = v.value.data() + v.value.size();
        const auto r = std::from_chars(v.value.data(), end, v.number);
        return r.ec == std::errc() && r.ptr == end && std::isfinite(v.number);
    }
    bool object(JsonValue& obj, unsigned depth) {
        if (!take('{')) return false;
        space();
        if (take('}')) return true;
        do {
            space();
            std::string key;
            if (!string(key)) return false;
            space();
            if (!take(':')) return false;
            space();
            auto [it, inserted] = obj.fields.try_emplace(key);
            if (!inserted) return false;
            if (depth && !input_.empty() && input_.front() == '{') {
                if (!object(it->second, depth - 1)) return false;
            } else if (!scalar(it->second)) return false;
            space();
        } while (take(','));
        return take('}');
    }

public:
    explicit JsonReader(std::string_view text) : input_(text) {}
    bool read(JsonValue& root, unsigned depth = 0) {
        if (input_.size() > kMaxJsonBytes || depth > 1) return false;
        space();
        if (!object(root, depth)) return false;
        space();
        return input_.empty();
    }
};

} // namespace cv84x6::sim::detail
