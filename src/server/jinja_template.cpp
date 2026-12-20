#include "jinja_template.h"
#include "../core/json_format.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <utility>
#include <variant>
#include <vector>

namespace fusionrt::agent {
namespace {

constexpr int kMaxEvalDepth = 64;
constexpr int kMaxAstDepth = 128;
constexpr size_t kMinEvalSteps = 2000000;
constexpr size_t kMaxEvalStepsCap = 50000000;
constexpr size_t kMaxRangeLen = 1048576;
constexpr size_t kMaxOutputBytes = 64 * 1024 * 1024;

struct MacroDef;

struct Value {
    JsonValue json;
    bool defined = true;
    bool callable = false;  // Only the evaluator can bind a function name.
    std::shared_ptr<JsonObject> ns;  // Mutable Jinja namespace(...) reference.

    const MacroDef* macro = nullptr;  // The parsed template owns macros throughout evaluation.

    static Value undef() {
        Value v;
        v.defined = false;
        return v;
    }
    static Value from_json(JsonValue j) { return Value{std::move(j), true, false, {}}; }
    static Value function(const std::string& name, const MacroDef* macro = nullptr) {
        return Value{JsonValue(name), true, true, {}, macro};
    }
    static Value make_ns(JsonObject obj) {
        Value v;
        v.ns = std::make_shared<JsonObject>(std::move(obj));
        return v;
    }
    bool is_null() const { return !defined || (!ns && json.is_null()); }
    bool is_bool() const { return defined && !ns && json.is_bool(); }
    bool is_int() const { return defined && !ns && json.is_int(); }
    bool is_number() const { return defined && !ns && json.is_number(); }
    bool is_string() const { return defined && !callable && !ns && json.is_string(); }
    bool is_array() const { return defined && !ns && json.is_array(); }
    bool is_object() const { return defined && (ns != nullptr || json.is_object()); }
    const JsonObject& as_object() const { return ns ? *ns : json.as_object(); }
    JsonValue to_json_copy() const {
        if (!defined) return JsonValue(nullptr);
        if (ns) return JsonValue(*ns);
        return json;
    }
    bool truthy() const {
        if (!defined) return false;
        if (ns) return !ns->empty();
        if (json.is_null()) return false;
        if (json.is_bool()) return std::get<bool>(json.val);
        if (json.is_int()) return json.as_int() != 0;
        if (json.is_number()) return json.as_double() != 0.0;
        if (json.is_string()) return !json.as_string().empty();
        if (json.is_array()) return !json.as_array().empty();
        if (json.is_object()) return !json.as_object().empty();
        return false;
    }
    std::string to_string() const {
        if (!defined) return {};
        if (ns) return JsonValue(*ns).dump(0);
        if (json.is_null()) return "None";
        if (json.is_bool()) return std::get<bool>(json.val) ? "True" : "False";
        if (json.is_int()) return std::to_string(json.as_int());
        if (json.is_number()) {
            std::ostringstream os;
            os << json.as_double();
            return os.str();
        }
        if (json.is_string()) return json.as_string();
        return json.dump(0);
    }
};

bool values_equal(const Value& a, const Value& b, int depth = 0) {
    if (depth >= kMaxAstDepth) throw JinjaError("Value equality nesting limit exceeded in Jinja template");
    if (!a.defined && !b.defined) return true;
    if (!a.defined || !b.defined) return false;
    if (a.callable || b.callable) return a.callable && b.callable && a.macro == b.macro && a.json.as_string() == b.json.as_string();
    if (a.is_null() && b.is_null()) return true;
    if (a.is_bool() && b.is_bool()) return std::get<bool>(a.json.val) == std::get<bool>(b.json.val);
    if (a.is_number() && b.is_number()) return a.json.as_double() == b.json.as_double();
    if (a.is_string() && b.is_string()) return a.json.as_string() == b.json.as_string();
    if (a.is_array() && b.is_array()) {
        const auto& la = a.json.as_array();
        const auto& lb = b.json.as_array();
        if (la.size() != lb.size()) return false;
        for (size_t i = 0; i < la.size(); ++i)
            if (!values_equal(Value::from_json(la[i]), Value::from_json(lb[i]), depth + 1)) return false;
        return true;
    }
    if (a.is_object() && b.is_object()) {
        const auto& oa = a.as_object();
        const auto& ob = b.as_object();
        if (oa.size() != ob.size()) return false;
        for (const auto& [k, v] : oa) {
            auto it = ob.find(k);
            if (it == ob.end() || !values_equal(Value::from_json(v), Value::from_json(it->second), depth + 1)) return false;
        }
        return true;
    }
    return false;
}

int compare_values(const Value& a, const Value& b) {
    if (a.is_number() && b.is_number()) {
        const double da = a.json.as_double(), db = b.json.as_double();
        return da < db ? -1 : da > db ? 1 : 0;
    }
    if (a.is_string() && b.is_string()) {
        const int c = a.json.as_string().compare(b.json.as_string());
        return c < 0 ? -1 : c > 0 ? 1 : 0;
    }
    throw JinjaError("Cannot order incompatible values in Jinja template");
}

std::string trim_chars(std::string_view sv, std::string_view chars, bool left, bool right) {
    if (left) {
        while (!sv.empty() && chars.find(sv.front()) != std::string_view::npos) sv.remove_prefix(1);
    }
    if (right) {
        while (!sv.empty() && chars.find(sv.back()) != std::string_view::npos) sv.remove_suffix(1);
    }
    return std::string(sv);
}

std::string replace_all(std::string_view src, std::string_view from, std::string_view to) {
    if (from.empty()) return std::string(src);
    std::string out;
    size_t pos = 0;
    while (pos < src.size()) {
        const size_t hit = src.find(from, pos);
        if (hit == std::string_view::npos) {
            out.append(src.substr(pos));
            break;
        }
        out.append(src.substr(pos, hit - pos));
        out.append(to);
        pos = hit + from.size();
    }
    return out;
}

std::string to_lower_str(std::string_view s) {
    std::string out(s.size(), '\0');
    std::transform(s.begin(), s.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string to_upper_str(std::string_view s) {
    std::string out(s.size(), '\0');
    std::transform(s.begin(), s.end(), out.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    return out;
}

// ============================================================================
// Expression Lexer
// ============================================================================
enum class TokKind {
    eof, ident, str, integer, floating,
    lparen, rparen, lbrack, rbrack, lbrace, rbrace,
    dot, comma, colon, pipe, tilde,
    plus, minus, star, slash, dslash, percent,
    eq, ne, lt, le, gt, ge, assign,
};

struct Token {
    TokKind kind = TokKind::eof;
    std::string text;
    int64_t ival = 0;
    double fval = 0.0;
};

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) out.push_back(static_cast<char>(cp));
    else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

std::vector<Token> lex_expr(std::string_view s) {
    std::vector<Token> out;
    size_t i = 0;
    while (i < s.size()) {
        if (std::isspace(static_cast<unsigned char>(s[i]))) { ++i; continue; }
        const char c = s[i];
        if (c == '\'' || c == '"') {
            const char q = c;
            ++i;
            std::string val;
            while (i < s.size() && s[i] != q) {
                if (s[i] == '\\' && i + 1 < s.size()) {
                    ++i;
                    switch (s[i]) {
                        case 'n': val.push_back('\n'); break;
                        case 'r': val.push_back('\r'); break;
                        case 't': val.push_back('\t'); break;
                        case '\\': val.push_back('\\'); break;
                        case '\'': val.push_back('\''); break;
                        case '"': val.push_back('"'); break;
                        case 'u':
                            if (i + 4 < s.size()) {
                                uint32_t cp = 0;
                                bool ok = true;
                                for (int k = 1; k <= 4; ++k) {
                                    const char h = s[i + k];
                                    cp <<= 4;
                                    if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                                    else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                                    else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                                    else { ok = false; break; }
                                }
                                if (ok) { append_utf8(val, cp); i += 4; }
                                else val.push_back('u');
                            } else val.push_back('u');
                            break;
                        default: val.push_back(s[i]); break;
                    }
                    ++i;
                } else {
                    val.push_back(s[i++]);
                }
            }
            if (i >= s.size()) throw JinjaError("Unterminated string literal in Jinja template");
            ++i;
            out.push_back({TokKind::str, std::move(val), 0, 0.0});
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            size_t j = i;
            bool is_float = false;
            while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
            if (j + 1 < s.size() && s[j] == '.' && std::isdigit(static_cast<unsigned char>(s[j + 1]))) {
                is_float = true;
                ++j;
                while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
            }
            std::string num(s.substr(i, j - i));
            Token t;
            if (is_float) { t.kind = TokKind::floating; t.fval = std::stod(num); }
            else { t.kind = TokKind::integer; t.ival = std::stoll(num); }
            t.text = std::move(num);
            out.push_back(std::move(t));
            i = j;
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t j = i;
            while (j < s.size() && (std::isalnum(static_cast<unsigned char>(s[j])) || s[j] == '_')) ++j;
            out.push_back({TokKind::ident, std::string(s.substr(i, j - i)), 0, 0.0});
            i = j;
            continue;
        }
        auto two = [&](const char* sym, TokKind k) {
            if (i + 1 < s.size() && s[i] == sym[0] && s[i + 1] == sym[1]) {
                out.push_back({k, sym, 0, 0.0});
                i += 2;
                return true;
            }
            return false;
        };
        if (two("==", TokKind::eq) || two("!=", TokKind::ne) || two("<=", TokKind::le) ||
            two(">=", TokKind::ge) || two("//", TokKind::dslash)) continue;
        TokKind single = TokKind::eof;
        switch (c) {
            case '(': single = TokKind::lparen; break;
            case ')': single = TokKind::rparen; break;
            case '[': single = TokKind::lbrack; break;
            case ']': single = TokKind::rbrack; break;
            case '{': single = TokKind::lbrace; break;
            case '}': single = TokKind::rbrace; break;
            case '.': single = TokKind::dot; break;
            case ',': single = TokKind::comma; break;
            case ':': single = TokKind::colon; break;
            case '|': single = TokKind::pipe; break;
            case '~': single = TokKind::tilde; break;
            case '+': single = TokKind::plus; break;
            case '-': single = TokKind::minus; break;
            case '*': single = TokKind::star; break;
            case '/': single = TokKind::slash; break;
            case '%': single = TokKind::percent; break;
            case '<': single = TokKind::lt; break;
            case '>': single = TokKind::gt; break;
            case '=': single = TokKind::assign; break;
            default: throw JinjaError(std::string("Unexpected character in Jinja expression: ") + c);
        }
        out.push_back({single, std::string(1, c), 0, 0.0});
        ++i;
    }
    out.push_back({TokKind::eof, {}, 0, 0.0});
    return out;
}

// ============================================================================
// Template Block AST
// ============================================================================
struct Node;
using NodeList = std::vector<std::unique_ptr<Node>>;

struct MacroDef {
    std::string name;
    std::vector<std::string> params;
    std::vector<std::string> default_exprs;  // Empty string if required.
    NodeList body;
};

struct Node {
    enum class Kind { text, expr, set, if_stmt, for_stmt, macro, break_stmt, continue_stmt };
    Kind kind = Kind::text;
    std::string text;      // literal text, expr source, or set target
    std::string expr;      // rhs for set, iterable for for
    std::vector<std::string> vars;  // loop target vars or set tuple targets
    struct Branch { std::string cond; NodeList body; };
    std::vector<Branch> branches;
    NodeList else_body;
    std::shared_ptr<MacroDef> macro;
};

struct RawPart {
    enum class Kind { text, expr, stmt };
    Kind kind;
    std::string content;
};

std::vector<RawPart> tokenize_template(std::string_view src) {
    std::vector<RawPart> parts;
    size_t pos = 0;
    bool trim_next_lead = false;
    auto push_text = [&](std::string_view chunk) {
        if (trim_next_lead) {
            size_t k = 0;
            while (k < chunk.size() && std::isspace(static_cast<unsigned char>(chunk[k]))) ++k;
            chunk.remove_prefix(k);
            trim_next_lead = false;
        }
        if (!chunk.empty()) parts.push_back({RawPart::Kind::text, std::string(chunk)});
    };
    auto trim_prev_trail = [&](bool horizontal_only) {
        if (parts.empty() || parts.back().kind != RawPart::Kind::text) return;
        auto& s = parts.back().content;
        if (horizontal_only) {
            size_t k = s.size();
            while (k > 0 && (s[k - 1] == ' ' || s[k - 1] == '\t')) --k;
            if (k == 0 || s[k - 1] == '\n') s.resize(k);
        } else {
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        }
        if (s.empty()) parts.pop_back();
    };
    while (pos < src.size()) {
        size_t next = std::string_view::npos;
        char open_ch = 0;
        for (size_t i = pos; i + 1 < src.size(); ++i) {
            if (src[i] == '{' && (src[i + 1] == '{' || src[i + 1] == '%' || src[i + 1] == '#')) {
                next = i;
                open_ch = src[i + 1];
                break;
            }
        }
        if (next == std::string_view::npos) {
            push_text(src.substr(pos));
            break;
        }
        push_text(src.substr(pos, next - pos));
        const char close_ch = open_ch == '{' ? '}' : open_ch;
        // Scan for matching closing delimiter respecting quoted strings inside {{ }} / {% %}.
        size_t end = std::string_view::npos;
        if (open_ch == '#') {
            end = src.find("#}", next + 2);
        } else {
            char quote = 0;
            for (size_t i = next + 2; i + 1 < src.size(); ++i) {
                if (quote) {
                    if (src[i] == '\\' && i + 1 < src.size()) { ++i; continue; }
                    if (src[i] == quote) quote = 0;
                } else {
                    if (src[i] == '\'' || src[i] == '"') quote = src[i];
                    else if (src[i] == close_ch && src[i + 1] == '}') { end = i; break; }
                }
            }
        }
        if (end == std::string_view::npos) throw JinjaError("Unclosed Jinja tag");
        std::string_view inner = src.substr(next + 2, end - (next + 2));
        bool trim_l = false, trim_r = false;
        if (!inner.empty() && (inner.front() == '-' || inner.front() == '+')) {
            trim_l = inner.front() == '-';
            inner.remove_prefix(1);
        }
        if (!inner.empty() && (inner.back() == '-' || inner.back() == '+')) {
            trim_r = inner.back() == '-';
            inner.remove_suffix(1);
        }
        if (trim_l) trim_prev_trail(false);
        else if (open_ch == '%' || open_ch == '#') trim_prev_trail(true);  // lstrip_blocks
        pos = end + 2;
        if (trim_r) {
            trim_next_lead = true;
        } else if (open_ch == '%' || open_ch == '#') {
            // trim_blocks: drop a single immediate newline after a block/comment tag.
            if (pos < src.size() && src[pos] == '\r' && pos + 1 < src.size() && src[pos + 1] == '\n') pos += 2;
            else if (pos < src.size() && src[pos] == '\n') ++pos;
        }
        if (open_ch != '#') {
            const auto trimmed = trim_chars(inner, " \t\r\n", true, true);
            parts.push_back({open_ch == '{' ? RawPart::Kind::expr : RawPart::Kind::stmt, trimmed});
        }
    }
    return parts;
}

std::vector<std::string> split_top_level(std::string_view s, char delim) {
    std::vector<std::string> out;
    int depth = 0;
    char q = 0;
    size_t start = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (q) {
            if (c == '\\' && i + 1 < s.size()) { ++i; continue; }
            if (c == q) q = 0;
            continue;
        }
        if (c == '\'' || c == '"') { q = c; continue; }
        if (c == '(' || c == '[' || c == '{') ++depth;
        else if (c == ')' || c == ']' || c == '}') --depth;
        else if (c == delim && depth == 0) {
            out.push_back(trim_chars(s.substr(start, i - start), " \t\r\n", true, true));
            start = i + 1;
        }
    }
    auto last = trim_chars(s.substr(start), " \t\r\n", true, true);
    if (!last.empty() || !out.empty()) out.push_back(std::move(last));
    return out;
}

bool starts_with_kw(std::string_view s, std::string_view kw) {
    if (!s.starts_with(kw)) return false;
    if (s.size() == kw.size()) return true;
    const unsigned char c = static_cast<unsigned char>(s[kw.size()]);
    return !std::isalnum(c) && c != '_';
}

NodeList parse_nodes(const std::vector<RawPart>& parts, size_t& idx,
                     const std::vector<std::string_view>& stop_kws, std::string* stopped_at = nullptr,
                     int depth = 0) {
    if (depth >= kMaxAstDepth) throw JinjaError("Template block nesting limit exceeded in Jinja template");
    NodeList list;
    while (idx < parts.size()) {
        const auto& p = parts[idx];
        if (p.kind == RawPart::Kind::text) {
            auto n = std::make_unique<Node>();
            n->kind = Node::Kind::text;
            n->text = p.content;
            list.push_back(std::move(n));
            ++idx;
            continue;
        }
        if (p.kind == RawPart::Kind::expr) {
            auto n = std::make_unique<Node>();
            n->kind = Node::Kind::expr;
            n->expr = p.content;
            list.push_back(std::move(n));
            ++idx;
            continue;
        }
        const std::string_view st = p.content;
        for (const auto kw : stop_kws) {
            if (starts_with_kw(st, kw)) {
                if (stopped_at) *stopped_at = std::string(kw);
                return list;
            }
        }
        ++idx;
        if (starts_with_kw(st, "set")) {
            auto rest = trim_chars(st.substr(3), " \t\r\n", true, true);
            size_t eq = std::string_view::npos;
            for (size_t i = 0; i < rest.size(); ++i) {
                if (rest[i] == '=' && (i == 0 || (rest[i - 1] != '!' && rest[i - 1] != '<' && rest[i - 1] != '>')) &&
                    (i + 1 >= rest.size() || rest[i + 1] != '=')) {
                    eq = i;
                    break;
                }
            }
            auto n = std::make_unique<Node>();
            n->kind = Node::Kind::set;
            if (eq == std::string::npos) {
                // Block form {% set x %}...{% endset %}
                n->text = rest;
                std::string stop;
                auto body = parse_nodes(parts, idx, {"endset"}, &stop, depth + 1);
                if (stop != "endset") throw JinjaError("Missing endset in Jinja template");
                ++idx;
                n->branches.push_back({"", std::move(body)});
            } else {
                n->text = trim_chars(std::string_view(rest).substr(0, eq), " \t\r\n", true, true);
                n->expr = trim_chars(std::string_view(rest).substr(eq + 1), " \t\r\n", true, true);
            }
            list.push_back(std::move(n));
        } else if (starts_with_kw(st, "if")) {
            auto n = std::make_unique<Node>();
            n->kind = Node::Kind::if_stmt;
            std::string cond = trim_chars(st.substr(2), " \t\r\n", true, true);
            while (true) {
                std::string stop;
                auto body = parse_nodes(parts, idx, {"elif", "else", "endif"}, &stop, depth + 1);
                n->branches.push_back({std::move(cond), std::move(body)});
                if (stop == "elif") {
                    cond = trim_chars(std::string_view(parts[idx].content).substr(4), " \t\r\n", true, true);
                    ++idx;
                } else if (stop == "else") {
                    ++idx;
                    n->else_body = parse_nodes(parts, idx, {"endif"}, &stop, depth + 1);
                    if (stop != "endif") throw JinjaError("Missing endif in Jinja template");
                    ++idx;
                    break;
                } else if (stop == "endif") {
                    ++idx;
                    break;
                } else {
                    throw JinjaError("Unclosed if block in Jinja template");
                }
            }
            list.push_back(std::move(n));
        } else if (starts_with_kw(st, "for")) {
            auto rest = trim_chars(st.substr(3), " \t\r\n", true, true);
            const size_t in_pos = rest.find(" in ");
            if (in_pos == std::string::npos) throw JinjaError("Malformed for loop in Jinja template");
            auto n = std::make_unique<Node>();
            n->kind = Node::Kind::for_stmt;
            n->vars = split_top_level(std::string_view(rest).substr(0, in_pos), ',');
            n->expr = trim_chars(std::string_view(rest).substr(in_pos + 4), " \t\r\n", true, true);
            std::string stop;
            auto body = parse_nodes(parts, idx, {"else", "endfor"}, &stop, depth + 1);
            n->branches.push_back({"", std::move(body)});
            if (stop == "else") {
                ++idx;
                n->else_body = parse_nodes(parts, idx, {"endfor"}, &stop, depth + 1);
            }
            if (stop != "endfor") throw JinjaError("Unclosed for block in Jinja template");
            ++idx;
            list.push_back(std::move(n));
        } else if (starts_with_kw(st, "macro")) {
            auto rest = trim_chars(st.substr(5), " \t\r\n", true, true);
            const size_t lp = rest.find('(');
            const size_t rp = rest.rfind(')');
            if (lp == std::string::npos || rp == std::string::npos || rp < lp)
                throw JinjaError("Malformed macro definition in Jinja template");
            auto def = std::make_shared<MacroDef>();
            def->name = trim_chars(std::string_view(rest).substr(0, lp), " \t\r\n", true, true);
            const auto param_str = trim_chars(std::string_view(rest).substr(lp + 1, rp - lp - 1), " \t\r\n", true, true);
            if (!param_str.empty()) {
                for (const auto& pspec : split_top_level(param_str, ',')) {
                    const size_t eq = pspec.find('=');
                    if (eq == std::string::npos) {
                        def->params.push_back(pspec);
                        def->default_exprs.emplace_back();
                    } else {
                        def->params.push_back(trim_chars(std::string_view(pspec).substr(0, eq), " \t\r\n", true, true));
                        def->default_exprs.push_back(trim_chars(std::string_view(pspec).substr(eq + 1), " \t\r\n", true, true));
                    }
                }
            }
            std::string stop;
            def->body = parse_nodes(parts, idx, {"endmacro"}, &stop, depth + 1);
            if (stop != "endmacro") throw JinjaError("Unclosed macro block in Jinja template");
            ++idx;
            auto n = std::make_unique<Node>();
            n->kind = Node::Kind::macro;
            n->macro = std::move(def);
            list.push_back(std::move(n));
        } else if (starts_with_kw(st, "generation")) {
            std::string stop;
            auto body = parse_nodes(parts, idx, {"endgeneration"}, &stop, depth + 1);
            if (stop != "endgeneration") throw JinjaError("Unclosed generation block in Jinja template");
            ++idx;
            for (auto& child : body) list.push_back(std::move(child));
        } else if (starts_with_kw(st, "break")) {
            auto n = std::make_unique<Node>();
            n->kind = Node::Kind::break_stmt;
            list.push_back(std::move(n));
        } else if (starts_with_kw(st, "continue")) {
            auto n = std::make_unique<Node>();
            n->kind = Node::Kind::continue_stmt;
            list.push_back(std::move(n));
        } else {
            throw JinjaError("Unsupported Jinja statement: " + std::string(st));
        }
    }
    return list;
}

// ============================================================================
// Evaluator
// ============================================================================
struct Env {
    std::vector<std::map<std::string, Value>> scopes;
    size_t steps = 0;
    size_t max_steps = kMinEvalSteps;
    int depth = 0;
    bool hit_break = false;
    bool hit_continue = false;

    void tick() {
        if (++steps > max_steps) throw JinjaError("Jinja template exceeded maximum step limit");
    }
    Value lookup(const std::string& name) const {
        for (auto it = scopes.rbegin(); it != scopes.rend(); ++it) {
            if (auto found = it->find(name); found != it->end()) return found->second;
        }
        return Value::undef();
    }
    void set_local(const std::string& name, Value val) {
        scopes.back()[name] = std::move(val);
    }
};

struct CallArgs {
    std::vector<Value> pos;
    std::map<std::string, Value> kw;
};

Value eval_expr(std::string_view expr_src, Env& env);
void exec_nodes(const NodeList& nodes, Env& env, std::string& out);

class ExprParser {
public:
    ExprParser(std::vector<Token> toks, Env& env) : toks_(std::move(toks)), env_(env) {}

    Value parse() {
        Value v = parse_ternary();
        if (cur().kind != TokKind::eof)
            throw JinjaError("Unexpected token in Jinja expression: " + cur().text);
        return v;
    }

private:
    const Token& cur() const { return toks_[pos_]; }
    const Token& peek(size_t off = 1) const { return toks_[std::min(pos_ + off, toks_.size() - 1)]; }
    Token take() { return toks_[pos_++]; }
    bool match(TokKind k) {
        if (cur().kind == k) { ++pos_; return true; }
        return false;
    }
    bool match_kw(std::string_view kw) {
        if (cur().kind == TokKind::ident && cur().text == kw) { ++pos_; return true; }
        return false;
    }
    void expect(TokKind k, const char* what) {
        if (!match(k)) throw JinjaError(std::string("Expected ") + what + " in Jinja expression");
    }

    struct ScopedEval {
        bool& flag;
        bool prev;
        ScopedEval(bool& f, bool next) : flag(f), prev(f) { flag = next; }
        ~ScopedEval() { flag = prev; }
    };

    struct ScopedExprDepth {
        int& depth;
        explicit ScopedExprDepth(int& d) : depth(d) {
            if (++depth > kMaxAstDepth) throw JinjaError("Expression nesting limit exceeded in Jinja template");
        }
        ~ScopedExprDepth() { --depth; }
    };

    static std::string concat_bounded(const std::string& a, const std::string& b) {
        if (a.size() > kMaxOutputBytes || b.size() > kMaxOutputBytes - a.size())
            throw JinjaError("Jinja string operation exceeded maximum output limit");
        std::string out;
        out.reserve(a.size() + b.size());
        out += a;
        out += b;
        return out;
    }

    bool has_top_level_ternary_if() const {
        int depth = 0;
        for (size_t i = pos_; i < toks_.size(); ++i) {
            const auto k = toks_[i].kind;
            if (k == TokKind::lparen || k == TokKind::lbrack || k == TokKind::lbrace) ++depth;
            else if (k == TokKind::rparen || k == TokKind::rbrack || k == TokKind::rbrace) {
                if (depth == 0) return false;
                --depth;
            } else if (depth == 0) {
                if (k == TokKind::eof || k == TokKind::comma || k == TokKind::colon) return false;
                if (k == TokKind::ident && toks_[i].text == "if") return true;
            }
        }
        return false;
    }

    Value parse_ternary() {
        ScopedExprDepth depth_guard(expr_depth_);
        if (eval_ && has_top_level_ternary_if()) {
            const size_t lhs_pos = pos_;
            {
                ScopedEval skip(eval_, false);
                (void)parse_or();
            }
            if (match_kw("if")) {
                Value cond = parse_or();
                if (cond.truthy()) {
                    if (match_kw("else")) {
                        ScopedEval skip(eval_, false);
                        (void)parse_ternary();
                    }
                    const size_t end_pos = pos_;
                    pos_ = lhs_pos;
                    Value lhs = parse_or();
                    pos_ = end_pos;
                    return lhs;
                }
                if (match_kw("else")) return parse_ternary();
                return Value::from_json(JsonValue(std::string{}));
            }
            pos_ = lhs_pos;
        }
        Value lhs = parse_or();
        if (match_kw("if")) {
            Value cond = parse_or();
            if (match_kw("else")) {
                ScopedEval guard(eval_, eval_ && !cond.truthy());
                Value rhs = parse_ternary();
                return !eval_ ? Value::undef() : (cond.truthy() ? lhs : rhs);
            }
            return !eval_ ? Value::undef() : (cond.truthy() ? lhs : Value::from_json(JsonValue(std::string{})));
        }
        return lhs;
    }

    Value parse_or() {
        Value v = parse_and();
        while (match_kw("or")) {
            const bool eval_rhs = eval_ && !v.truthy();
            ScopedEval guard(eval_, eval_rhs);
            Value r = parse_and();
            if (eval_rhs) v = std::move(r);
        }
        return v;
    }

    Value parse_and() {
        Value v = parse_not();
        while (match_kw("and")) {
            const bool eval_rhs = eval_ && v.truthy();
            ScopedEval guard(eval_, eval_rhs);
            Value r = parse_not();
            if (eval_rhs) v = std::move(r);
        }
        return v;
    }

    Value parse_not() {
        if (match_kw("not")) {
            ScopedExprDepth depth_guard(expr_depth_);
            Value v = parse_not();
            return eval_ ? Value::from_json(JsonValue(!v.truthy())) : Value::undef();
        }
        return parse_compare();
    }

    Value parse_compare() {
        Value v = parse_concat();
        while (true) {
            if (match(TokKind::eq)) { Value r = parse_concat(); if (eval_) v = Value::from_json(JsonValue(values_equal(v, r))); }
            else if (match(TokKind::ne)) { Value r = parse_concat(); if (eval_) v = Value::from_json(JsonValue(!values_equal(v, r))); }
            else if (match(TokKind::lt)) { Value r = parse_concat(); if (eval_) v = Value::from_json(JsonValue(compare_values(v, r) < 0)); }
            else if (match(TokKind::le)) { Value r = parse_concat(); if (eval_) v = Value::from_json(JsonValue(compare_values(v, r) <= 0)); }
            else if (match(TokKind::gt)) { Value r = parse_concat(); if (eval_) v = Value::from_json(JsonValue(compare_values(v, r) > 0)); }
            else if (match(TokKind::ge)) { Value r = parse_concat(); if (eval_) v = Value::from_json(JsonValue(compare_values(v, r) >= 0)); }
            else if (match_kw("in")) { Value r = parse_concat(); if (eval_) v = Value::from_json(JsonValue(contains_value(r, v))); }
            else if (cur().kind == TokKind::ident && cur().text == "not" &&
                     peek().kind == TokKind::ident && peek().text == "in") {
                pos_ += 2;
                Value r = parse_concat();
                if (eval_) v = Value::from_json(JsonValue(!contains_value(r, v)));
            } else if (match_kw("is")) {
                bool neg = match_kw("not");
                if (cur().kind != TokKind::ident) throw JinjaError("Expected test name after 'is'");
                std::string test_name = take().text;
                CallArgs args;
                if (cur().kind == TokKind::lparen) args = parse_call_args();
                if (eval_) {
                    bool ok = apply_test(v, test_name, args);
                    v = Value::from_json(JsonValue(neg ? !ok : ok));
                }
            } else break;
        }
        return v;
    }

    Value parse_concat() {
        Value v = parse_add();
        while (match(TokKind::tilde)) {
            Value r = parse_add();
            if (eval_) v = Value::from_json(JsonValue(concat_bounded(v.to_string(), r.to_string())));
        }
        return v;
    }

    Value parse_add() {
        Value v = parse_mul();
        while (true) {
            if (match(TokKind::plus)) {
                Value r = parse_mul();
                if (!eval_) continue;
                if (v.is_string() || r.is_string()) {
                    v = Value::from_json(JsonValue(concat_bounded(v.to_string(), r.to_string())));
                } else if (v.is_array() && r.is_array()) {
                    JsonArray arr = v.json.as_array();
                    const auto& rb = r.json.as_array();
                    arr.insert(arr.end(), rb.begin(), rb.end());
                    v = Value::from_json(JsonValue(std::move(arr)));
                } else if (v.is_int() && r.is_int()) {
                    v = Value::from_json(JsonValue(v.json.as_int() + r.json.as_int()));
                } else if (v.is_number() && r.is_number()) {
                    v = Value::from_json(JsonValue(v.json.as_double() + r.json.as_double()));
                } else {
                    v = Value::from_json(JsonValue(concat_bounded(v.to_string(), r.to_string())));
                }
            } else if (match(TokKind::minus)) {
                Value r = parse_mul();
                if (!eval_) continue;
                if (v.is_int() && r.is_int()) v = Value::from_json(JsonValue(v.json.as_int() - r.json.as_int()));
                else v = Value::from_json(JsonValue(v.json.as_double() - r.json.as_double()));
            } else break;
        }
        return v;
    }

    Value parse_mul() {
        Value v = parse_unary();
        while (true) {
            if (match(TokKind::star)) {
                Value r = parse_unary();
                if (!eval_) continue;
                if ((v.is_string() && r.is_int()) || (v.is_int() && r.is_string())) {
                    const std::string& str = v.is_string() ? v.json.as_string() : r.json.as_string();
                    const int64_t count = v.is_int() ? v.json.as_int() : r.json.as_int();
                    std::string out;
                    if (count > 0 && !str.empty()) {
                        const uint64_t ucount = static_cast<uint64_t>(count);
                        if (ucount > kMaxOutputBytes / str.size())
                            throw JinjaError("String repetition exceeded maximum output limit");
                        out.reserve(static_cast<size_t>(ucount) * str.size());
                        for (int64_t k = 0; k < count; ++k) out += str;
                    }
                    v = Value::from_json(JsonValue(std::move(out)));
                } else if (v.is_int() && r.is_int()) {
                    v = Value::from_json(JsonValue(v.json.as_int() * r.json.as_int()));
                } else {
                    v = Value::from_json(JsonValue(v.json.as_double() * r.json.as_double()));
                }
            } else if (match(TokKind::slash)) {
                Value r = parse_unary();
                if (eval_) {
                    const double d = r.json.as_double();
                    if (d == 0.0) throw JinjaError("Division by zero in Jinja template");
                    v = Value::from_json(JsonValue(v.json.as_double() / d));
                }
            } else if (match(TokKind::dslash)) {
                Value r = parse_unary();
                if (eval_) {
                    const double d = r.json.as_double();
                    if (d == 0.0) throw JinjaError("Division by zero in Jinja template");
                    v = Value::from_json(JsonValue(static_cast<int64_t>(std::floor(v.json.as_double() / d))));
                }
            } else if (match(TokKind::percent)) {
                Value r = parse_unary();
                if (eval_) {
                    const int64_t d = r.json.as_int();
                    if (d == 0) throw JinjaError("Modulo by zero in Jinja template");
                    v = Value::from_json(JsonValue(v.json.as_int() % d));
                }
            } else break;
        }
        return v;
    }

    Value parse_unary() {
        if (match(TokKind::minus)) {
            ScopedExprDepth depth_guard(expr_depth_);
            Value v = parse_unary();
            if (!eval_) return Value::undef();
            if (v.is_int()) return Value::from_json(JsonValue(-v.json.as_int()));
            return Value::from_json(JsonValue(-v.json.as_double()));
        }
        if (match(TokKind::plus)) {
            ScopedExprDepth depth_guard(expr_depth_);
            return parse_unary();
        }
        return parse_postfix();
    }

    CallArgs parse_call_args() {
        expect(TokKind::lparen, "'('");
        CallArgs args;
        while (cur().kind != TokKind::rparen && cur().kind != TokKind::eof) {
            if (cur().kind == TokKind::ident && peek().kind == TokKind::assign) {
                std::string k = take().text;
                take();  // '='
                args.kw[std::move(k)] = parse_ternary();
            } else {
                args.pos.push_back(parse_ternary());
            }
            if (!match(TokKind::comma)) break;
        }
        expect(TokKind::rparen, "')'");
        return args;
    }

    Value parse_postfix() {
        if (eval_) env_.tick();
        Value v = parse_primary();
        while (true) {
            if (match(TokKind::dot)) {
                if (cur().kind != TokKind::ident) throw JinjaError("Expected attribute name after '.'");
                std::string attr = take().text;
                if (cur().kind == TokKind::lparen) {
                    CallArgs args = parse_call_args();
                    if (eval_) v = call_method(v, attr, args);
                } else {
                    if (eval_) v = get_attr(v, attr);
                }
            } else if (match(TokKind::lbrack)) {
                // Support both index [i] and slice [start:stop:step]
                std::optional<Value> start, stop, step;
                bool is_slice = false;
                if (cur().kind != TokKind::colon) start = parse_ternary();
                if (match(TokKind::colon)) {
                    is_slice = true;
                    if (cur().kind != TokKind::rbrack && cur().kind != TokKind::colon) stop = parse_ternary();
                    if (match(TokKind::colon)) {
                        if (cur().kind != TokKind::rbrack) step = parse_ternary();
                    }
                }
                expect(TokKind::rbrack, "']'");
                if (eval_) v = is_slice ? apply_slice(v, start, stop, step) : get_index(v, start ? *start : Value::undef());
            } else if (match(TokKind::pipe)) {
                if (cur().kind != TokKind::ident) throw JinjaError("Expected filter name after '|'");
                std::string fname = take().text;
                CallArgs args;
                if (cur().kind == TokKind::lparen) args = parse_call_args();
                if (eval_) v = apply_filter(v, fname, args);
            } else break;
        }
        return v;
    }

    Value parse_primary() {
        const Token& t = cur();
        if (t.kind == TokKind::str) { auto s = take().text; return Value::from_json(JsonValue(std::move(s))); }
        if (t.kind == TokKind::integer) { auto x = take().ival; return Value::from_json(JsonValue(x)); }
        if (t.kind == TokKind::floating) { auto x = take().fval; return Value::from_json(JsonValue(x)); }
        if (t.kind == TokKind::lparen) {
            take();
            if (match(TokKind::rparen)) return Value::from_json(JsonValue(JsonArray{}));
            Value first = parse_ternary();
            if (match(TokKind::comma)) {
                JsonArray arr;
                arr.push_back(first.to_json_copy());
                while (cur().kind != TokKind::rparen && cur().kind != TokKind::eof) {
                    arr.push_back(parse_ternary().to_json_copy());
                    if (!match(TokKind::comma)) break;
                }
                expect(TokKind::rparen, "')'");
                return Value::from_json(JsonValue(std::move(arr)));
            }
            expect(TokKind::rparen, "')'");
            return first;
        }
        if (t.kind == TokKind::lbrack) {
            take();
            JsonArray arr;
            while (cur().kind != TokKind::rbrack && cur().kind != TokKind::eof) {
                arr.push_back(parse_ternary().to_json_copy());
                if (!match(TokKind::comma)) break;
            }
            expect(TokKind::rbrack, "']'");
            return Value::from_json(JsonValue(std::move(arr)));
        }
        if (t.kind == TokKind::lbrace) {
            take();
            JsonObject obj;
            while (cur().kind != TokKind::rbrace && cur().kind != TokKind::eof) {
                Value k = parse_ternary();
                expect(TokKind::colon, "':'");
                Value val = parse_ternary();
                obj[k.to_string()] = val.to_json_copy();
                if (!match(TokKind::comma)) break;
            }
            expect(TokKind::rbrace, "'}'");
            return Value::from_json(JsonValue(std::move(obj)));
        }
        if (t.kind == TokKind::ident) {
            std::string name = take().text;
            if (name == "true" || name == "True") return Value::from_json(JsonValue(true));
            if (name == "false" || name == "False") return Value::from_json(JsonValue(false));
            if (name == "none" || name == "None") return Value::from_json(JsonValue(nullptr));
            if (cur().kind == TokKind::lparen) {
                CallArgs args = parse_call_args();
                if (!eval_) return Value::undef();
                const auto fn = env_.lookup(name);
                if (!fn.callable) throw JinjaError("Unknown or non-callable Jinja function: " + name);
                return fn.macro ? call_macro(*fn.macro, args) : call_global(fn.json.as_string(), args);
            }
            return eval_ ? env_.lookup(name) : Value::undef();
        }
        throw JinjaError("Unexpected token in Jinja primary expression: " + t.text);
    }

    static bool contains_value(const Value& container, const Value& needle) {
        if (!container.defined) return false;
        if (container.is_string()) return container.json.as_string().find(needle.to_string()) != std::string::npos;
        if (container.is_array()) {
            for (const auto& item : container.json.as_array())
                if (values_equal(Value::from_json(item), needle)) return true;
            return false;
        }
        if (container.is_object()) return container.as_object().contains(needle.to_string());
        return false;
    }

    static Value get_attr(const Value& obj, const std::string& attr) {
        if (!obj.defined) return Value::undef();
        if (obj.is_object()) {
            const auto& m = obj.as_object();
            if (auto it = m.find(attr); it != m.end()) return Value::from_json(it->second);
            return Value::undef();
        }
        return Value::undef();
    }

    static Value get_index(const Value& obj, const Value& idx) {
        if (!obj.defined) return Value::undef();
        if (obj.is_object()) {
            const auto& m = obj.as_object();
            const std::string k = idx.to_string();
            if (auto it = m.find(k); it != m.end()) return Value::from_json(it->second);
            return Value::undef();
        }
        if (obj.is_array() && idx.is_int()) {
            const auto& a = obj.json.as_array();
            int64_t i = idx.json.as_int();
            if (i < 0) i += static_cast<int64_t>(a.size());
            if (i < 0 || static_cast<size_t>(i) >= a.size()) return Value::undef();
            return Value::from_json(a[static_cast<size_t>(i)]);
        }
        if (obj.is_string() && idx.is_int()) {
            const auto& s = obj.json.as_string();
            int64_t i = idx.json.as_int();
            if (i < 0) i += static_cast<int64_t>(s.size());
            if (i < 0 || static_cast<size_t>(i) >= s.size()) return Value::undef();
            return Value::from_json(JsonValue(std::string(1, s[static_cast<size_t>(i)])));
        }
        return Value::undef();
    }

    static Value apply_slice(const Value& obj, const std::optional<Value>& start,
                             const std::optional<Value>& stop, const std::optional<Value>& step_opt) {
        const int64_t step = (step_opt && step_opt->is_int()) ? step_opt->json.as_int() : 1;
        if (step == 0) throw JinjaError("Slice step cannot be zero in Jinja template");
        auto slice_bounds = [&](int64_t len) -> std::pair<int64_t, int64_t> {
            int64_t lo = 0, hi = 0;
            if (step > 0) {
                lo = (start && start->is_int()) ? start->json.as_int() : 0;
                hi = (stop && stop->is_int()) ? stop->json.as_int() : len;
                if (lo < 0) lo += len;
                if (hi < 0) hi += len;
                lo = std::clamp<int64_t>(lo, 0, len);
                hi = std::clamp<int64_t>(hi, 0, len);
            } else {
                lo = (start && start->is_int()) ? start->json.as_int() : (len - 1);
                hi = (stop && stop->is_int()) ? stop->json.as_int() : -len - 1;
                if (lo < 0) lo += len;
                if (stop && stop->is_int() && hi < 0) hi += len;
                lo = std::clamp<int64_t>(lo, -1, len - 1);
                hi = std::clamp<int64_t>(hi, -1, len - 1);
            }
            return {lo, hi};
        };
        if (obj.is_array()) {
            const auto& a = obj.json.as_array();
            const int64_t len = static_cast<int64_t>(a.size());
            const auto [lo, hi] = slice_bounds(len);
            JsonArray out;
            for (int64_t i = lo; step > 0 ? i < hi : i > hi; i += step)
                out.push_back(a[static_cast<size_t>(i)]);
            return Value::from_json(JsonValue(std::move(out)));
        }
        if (obj.is_string()) {
            const auto& s = obj.json.as_string();
            const int64_t len = static_cast<int64_t>(s.size());
            const auto [lo, hi] = slice_bounds(len);
            std::string out;
            for (int64_t i = lo; step > 0 ? i < hi : i > hi; i += step)
                out.push_back(s[static_cast<size_t>(i)]);
            return Value::from_json(JsonValue(std::move(out)));
        }
        return Value::undef();
    }

    static bool apply_test(const Value& v, std::string_view name, const CallArgs& args) {
        if (name == "callable") return v.callable;
        if (name == "defined") return v.defined;
        if (name == "undefined") return !v.defined;
        if (name == "none") return v.defined && v.is_null();
        if (name == "string") return v.is_string();
        if (name == "mapping") return v.is_object();
        if (name == "sequence") return v.is_array() || v.is_string();
        if (name == "iterable") return v.is_array() || v.is_string() || v.is_object();
        if (name == "boolean") return v.is_bool();
        if (name == "integer") return v.is_int();
        if (name == "number") return v.is_number();
        if (name == "true") return v.is_bool() && std::get<bool>(v.json.val);
        if (name == "false") return v.is_bool() && !std::get<bool>(v.json.val);
        if (name == "odd") return v.is_int() && (v.json.as_int() % 2 != 0);
        if (name == "even") return v.is_int() && (v.json.as_int() % 2 == 0);
        if (name == "in" && !args.pos.empty()) return contains_value(args.pos[0], v);
        if (name == "eq" && !args.pos.empty()) return values_equal(v, args.pos[0]);
        if (name == "ne" && !args.pos.empty()) return !values_equal(v, args.pos[0]);
        return false;
    }

    static Value call_method(const Value& obj, std::string_view name, const CallArgs& args) {
        if (obj.is_string()) {
            const std::string& s = obj.json.as_string();
            const std::string chars = !args.pos.empty() && args.pos[0].is_string()
                ? args.pos[0].json.as_string() : std::string(" \t\r\n");
            if (name == "strip") return Value::from_json(JsonValue(trim_chars(s, chars, true, true)));
            if (name == "lstrip") return Value::from_json(JsonValue(trim_chars(s, chars, true, false)));
            if (name == "rstrip") return Value::from_json(JsonValue(trim_chars(s, chars, false, true)));
            if (name == "lower") return Value::from_json(JsonValue(to_lower_str(s)));
            if (name == "upper") return Value::from_json(JsonValue(to_upper_str(s)));
            if (name == "startswith" && !args.pos.empty())
                return Value::from_json(JsonValue(s.starts_with(args.pos[0].to_string())));
            if (name == "endswith" && !args.pos.empty())
                return Value::from_json(JsonValue(s.ends_with(args.pos[0].to_string())));
            if (name == "replace" && args.pos.size() >= 2)
                return Value::from_json(JsonValue(replace_all(s, args.pos[0].to_string(), args.pos[1].to_string())));
            if (name == "find" && !args.pos.empty()) {
                const auto p = s.find(args.pos[0].to_string());
                return Value::from_json(JsonValue(p == std::string::npos ? int64_t{-1} : static_cast<int64_t>(p)));
            }
            if (name == "split") {
                JsonArray out;
                if (args.pos.empty() || args.pos[0].is_null()) {
                    size_t i = 0;
                    while (i < s.size()) {
                        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
                        if (i >= s.size()) break;
                        size_t j = i;
                        while (j < s.size() && !std::isspace(static_cast<unsigned char>(s[j]))) ++j;
                        out.emplace_back(s.substr(i, j - i));
                        i = j;
                    }
                } else {
                    const std::string sep = args.pos[0].to_string();
                    const int64_t maxsplit = args.pos.size() >= 2 && args.pos[1].is_int() ? args.pos[1].json.as_int() : -1;
                    size_t pos = 0;
                    int64_t splits = 0;
                    while (true) {
                        if (maxsplit >= 0 && splits >= maxsplit) { out.emplace_back(s.substr(pos)); break; }
                        const size_t hit = sep.empty() ? std::string::npos : s.find(sep, pos);
                        if (hit == std::string::npos) { out.emplace_back(s.substr(pos)); break; }
                        out.emplace_back(s.substr(pos, hit - pos));
                        pos = hit + sep.size();
                        ++splits;
                    }
                }
                return Value::from_json(JsonValue(std::move(out)));
            }
            if (name == "join" && !args.pos.empty() && args.pos[0].is_array()) {
                std::string res;
                const auto& arr = args.pos[0].json.as_array();
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i) {
                        if (s.size() > kMaxOutputBytes - res.size())
                            throw JinjaError("join() exceeded maximum output limit");
                        res += s;
                    }
                    const std::string item = Value::from_json(arr[i]).to_string();
                    if (item.size() > kMaxOutputBytes - res.size())
                        throw JinjaError("join() exceeded maximum output limit");
                    res += item;
                }
                return Value::from_json(JsonValue(std::move(res)));
            }
        }
        if (obj.is_object()) {
            const auto& m = obj.as_object();
            if (name == "get" && !args.pos.empty()) {
                if (auto it = m.find(args.pos[0].to_string()); it != m.end()) return Value::from_json(it->second);
                return args.pos.size() >= 2 ? args.pos[1] : Value::from_json(JsonValue(nullptr));
            }
            if (name == "items") {
                JsonArray out;
                for (const auto& [k, v] : m) out.emplace_back(JsonArray{JsonValue(k), v});
                return Value::from_json(JsonValue(std::move(out)));
            }
            if (name == "keys") {
                JsonArray out;
                for (const auto& [k, _] : m) out.emplace_back(k);
                return Value::from_json(JsonValue(std::move(out)));
            }
            if (name == "values") {
                JsonArray out;
                for (const auto& [_, v] : m) out.push_back(v);
                return Value::from_json(JsonValue(std::move(out)));
            }
        }
        throw JinjaError("Unsupported method call in Jinja template: ." + std::string(name));
    }

    static Value apply_filter(const Value& v, std::string_view name, const CallArgs& args) {
        if (name == "default" || name == "d") {
            const Value fallback = !args.pos.empty() ? args.pos[0] : Value::from_json(JsonValue(std::string{}));
            const bool boolean_mode = (args.pos.size() >= 2 && args.pos[1].truthy()) ||
                                      (args.kw.contains("boolean") && args.kw.at("boolean").truthy());
            if (!v.defined || (boolean_mode && !v.truthy())) return fallback;
            return v;
        }
        if (name == "trim") {
            const std::string chars = !args.pos.empty() ? args.pos[0].to_string() : std::string(" \t\r\n");
            return Value::from_json(JsonValue(trim_chars(v.to_string(), chars, true, true)));
        }
        if (name == "lower") return Value::from_json(JsonValue(to_lower_str(v.to_string())));
        if (name == "upper") return Value::from_json(JsonValue(to_upper_str(v.to_string())));
        if (name == "string") return Value::from_json(JsonValue(v.to_string()));
        if (name == "int") {
            if (v.is_int()) return v;
            if (v.is_number()) return Value::from_json(JsonValue(static_cast<int64_t>(v.json.as_double())));
            if (v.is_string()) {
                try { return Value::from_json(JsonValue(static_cast<int64_t>(std::stoll(v.json.as_string())))); }
                catch (...) {}
            }
            return Value::from_json(JsonValue(int64_t{0}));
        }
        if (name == "bool") return Value::from_json(JsonValue(v.truthy()));
        if (name == "length" || name == "count") {
            if (!v.defined) return Value::from_json(JsonValue(int64_t{0}));
            if (v.is_string()) return Value::from_json(JsonValue(static_cast<int64_t>(v.json.as_string().size())));
            if (v.is_array()) return Value::from_json(JsonValue(static_cast<int64_t>(v.json.as_array().size())));
            if (v.is_object()) return Value::from_json(JsonValue(static_cast<int64_t>(v.as_object().size())));
            return Value::from_json(JsonValue(int64_t{0}));
        }
        if (name == "tojson") {
            // Transformers uses Python json.dumps defaults. Its first positional
            // argument after the value is ensure_ascii, followed by indent and separators.
            const auto arg = [&](const char* key, size_t pos) -> const JsonValue* {
                if (auto it = args.kw.find(key); it != args.kw.end()) return &it->second.json;
                return args.pos.size() > pos ? &args.pos[pos].json : nullptr;
            };
            JsonFormat fmt{std::nullopt, ", ", ": ", kMaxOutputBytes};
            if (const auto* indent = arg("indent", 1); indent && indent->is_int()) {
                fmt.indent = static_cast<size_t>(std::max<int64_t>(0, indent->as_int()));
                fmt.item_separator = ",";
            }
            if (const auto* sep = arg("separators", 2); sep && !sep->is_null()) {
                if (!sep->is_array() || sep->as_array().size() != 2 ||
                    !sep->as_array()[0].is_string() || !sep->as_array()[1].is_string())
                    throw JinjaError("tojson separators must be a pair of strings");
                fmt.item_separator = sep->as_array()[0].as_string();
                fmt.key_separator = sep->as_array()[1].as_string();
            }
            try {
                return Value::from_json(JsonValue(format_json(v.to_json_copy(), fmt)));
            } catch (const std::length_error& e) {
                throw JinjaError(e.what());
            }
        }
        if (name == "items" || name == "dictsort") {
            if (!v.is_object()) return Value::from_json(JsonValue(JsonArray{}));
            JsonArray out;
            for (const auto& [k, val] : v.as_object()) out.emplace_back(JsonArray{JsonValue(k), val});
            return Value::from_json(JsonValue(std::move(out)));
        }
        if (name == "list") {
            if (v.is_array()) return v;
            if (v.is_object()) {
                JsonArray out;
                for (const auto& [k, _] : v.as_object()) out.emplace_back(k);
                return Value::from_json(JsonValue(std::move(out)));
            }
            if (v.is_string()) {
                JsonArray out;
                for (char c : v.json.as_string()) out.emplace_back(std::string(1, c));
                return Value::from_json(JsonValue(std::move(out)));
            }
            return Value::from_json(JsonValue(JsonArray{}));
        }
        if (name == "first") return v.is_array() && !v.json.as_array().empty() ? Value::from_json(v.json.as_array().front()) : Value::undef();
        if (name == "last") return v.is_array() && !v.json.as_array().empty() ? Value::from_json(v.json.as_array().back()) : Value::undef();
        if (name == "reverse") {
            if (v.is_array()) {
                JsonArray arr = v.json.as_array();
                std::reverse(arr.begin(), arr.end());
                return Value::from_json(JsonValue(std::move(arr)));
            }
            if (v.is_string()) {
                std::string s = v.json.as_string();
                std::reverse(s.begin(), s.end());
                return Value::from_json(JsonValue(std::move(s)));
            }
            return v;
        }
        if (name == "join") {
            const std::string sep = !args.pos.empty() ? args.pos[0].to_string() : std::string{};
            if (!v.is_array()) return Value::from_json(JsonValue(v.to_string()));
            std::string res;
            const auto& arr = v.json.as_array();
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i) {
                    if (sep.size() > kMaxOutputBytes - res.size())
                        throw JinjaError("join filter exceeded maximum output limit");
                    res += sep;
                }
                const std::string item = Value::from_json(arr[i]).to_string();
                if (item.size() > kMaxOutputBytes - res.size())
                    throw JinjaError("join filter exceeded maximum output limit");
                res += item;
            }
            return Value::from_json(JsonValue(std::move(res)));
        }
        if (name == "replace" && args.pos.size() >= 2)
            return Value::from_json(JsonValue(replace_all(v.to_string(), args.pos[0].to_string(), args.pos[1].to_string())));
        if (name == "selectattr" || name == "rejectattr") {
            if (!v.is_array() || args.pos.empty()) return Value::from_json(JsonValue(JsonArray{}));
            const bool reject = name == "rejectattr";
            const std::string attr = args.pos[0].to_string();
            const std::string test = args.pos.size() >= 2 ? args.pos[1].to_string() : std::string{};
            JsonArray out;
            for (const auto& item : v.json.as_array()) {
                const Value av = get_attr(Value::from_json(item), attr);
                bool match_val = false;
                if (test.empty()) match_val = av.truthy();
                else if (test == "equalto" || test == "eq") match_val = args.pos.size() >= 3 && values_equal(av, args.pos[2]);
                else if (test == "defined") match_val = av.defined;
                else if (test == "undefined") match_val = !av.defined;
                else if (test == "in") match_val = args.pos.size() >= 3 && contains_value(args.pos[2], av);
                if (match_val != reject) out.push_back(item);
            }
            return Value::from_json(JsonValue(std::move(out)));
        }
        if (name == "map") {
            if (!v.is_array()) return Value::from_json(JsonValue(JsonArray{}));
            JsonArray out;
            if (auto it = args.kw.find("attribute"); it != args.kw.end()) {
                const std::string attr = it->second.to_string();
                for (const auto& item : v.json.as_array()) out.push_back(get_attr(Value::from_json(item), attr).to_json_copy());
            } else if (!args.pos.empty()) {
                const std::string flt = args.pos[0].to_string();
                for (const auto& item : v.json.as_array()) out.push_back(apply_filter(Value::from_json(item), flt, {}).to_json_copy());
            }
            return Value::from_json(JsonValue(std::move(out)));
        }
        if (name == "sort" || name == "unique") {
            JsonArray arr;
            if (v.is_array()) {
                arr = v.json.as_array();
            } else if (v.is_object()) {
                for (const auto& [k, _] : v.as_object()) arr.emplace_back(k);
            } else {
                return v;
            }
            const size_t case_index = name == "sort" ? 1 : 0;
            bool reverse = !args.pos.empty() && args.pos[0].truthy();
            bool case_sensitive = args.pos.size() > case_index && args.pos[case_index].truthy();
            std::string attr;
            if (args.pos.size() > case_index + 1 && !args.pos[case_index + 1].is_null())
                attr = args.pos[case_index + 1].to_string();
            if (auto it = args.kw.find("reverse"); it != args.kw.end()) reverse = it->second.truthy();
            if (auto it = args.kw.find("case_sensitive"); it != args.kw.end()) case_sensitive = it->second.truthy();
            if (auto it = args.kw.find("attribute"); it != args.kw.end() && it->second.defined && !it->second.is_null())
                attr = it->second.to_string();
            auto resolve_key = [&](const JsonValue& item) -> Value {
                Value cur = Value::from_json(item);
                if (attr.empty()) return cur;
                size_t start = 0;
                while (start <= attr.size()) {
                    const size_t dot = attr.find('.', start);
                    const std::string part = dot == std::string::npos ? attr.substr(start) : attr.substr(start, dot - start);
                    cur = get_attr(cur, part);
                    if (dot == std::string::npos) break;
                    start = dot + 1;
                }
                return cur;
            };
            if (name == "unique") {
                // Preserve the first item, including its original case. As in Python,
                // bools compare equal to 0/1, and missing attributes differ from null.
                using Key = std::variant<bool, int64_t, double, std::string>;
                std::set<Key> seen;
                JsonArray out;
                for (auto& item : arr) {
                    const Value key = resolve_key(item);
                    Key id;
                    if (key.is_string()) id = case_sensitive ? key.json.as_string() : to_lower_str(key.json.as_string());
                    else if (key.is_int()) id = key.json.as_int();
                    else if (key.is_bool()) id = int64_t(key.truthy());
                    else if (key.is_number()) {
                        const double x = key.json.as_double();
                        constexpr double lower = static_cast<double>(std::numeric_limits<int64_t>::min());
                        if (x >= lower && x < -lower && x == std::trunc(x)) id = static_cast<int64_t>(x);
                        else id = x;
                    } else if (key.is_null()) id = key.defined;
                    else throw JinjaError("Unhashable key in Jinja unique filter");
                    if (seen.insert(std::move(id)).second) out.push_back(std::move(item));
                }
                return Value::from_json(JsonValue(std::move(out)));
            }
            auto cmp_val = [&](const auto& self, const Value& a, const Value& b, int depth) -> int {
                if (depth >= kMaxAstDepth) throw JinjaError("Sort comparison nesting limit exceeded in Jinja template");
                if (a.is_number() && b.is_number()) return compare_values(a, b);
                if (a.is_string() && b.is_string()) {
                    std::string sa = a.json.as_string(), sb = b.json.as_string();
                    if (!case_sensitive) {
                        for (char& c : sa) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                        for (char& c : sb) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    }
                    const int c = sa.compare(sb);
                    return c < 0 ? -1 : c > 0 ? 1 : 0;
                }
                if (a.is_array() && b.is_array()) {
                    const auto& la = a.json.as_array();
                    const auto& lb = b.json.as_array();
                    const size_t n = std::min(la.size(), lb.size());
                    for (size_t i = 0; i < n; ++i) {
                        const int c = self(self, Value::from_json(la[i]), Value::from_json(lb[i]), depth + 1);
                        if (c != 0) return c;
                    }
                    return la.size() < lb.size() ? -1 : la.size() > lb.size() ? 1 : 0;
                }
                const std::string sa = a.to_string(), sb = b.to_string();
                const int c = sa.compare(sb);
                return c < 0 ? -1 : c > 0 ? 1 : 0;
            };
            std::stable_sort(arr.begin(), arr.end(), [&](const JsonValue& lhs, const JsonValue& rhs) {
                const int c = cmp_val(cmp_val, resolve_key(lhs), resolve_key(rhs), 0);
                return reverse ? (c > 0) : (c < 0);
            });
            return Value::from_json(JsonValue(std::move(arr)));
        }
        if (name == "safe" || name == "escape") return v;
        throw JinjaError("Unsupported filter in Jinja template: |" + std::string(name));
    }

    Value call_global(const std::string& name, const CallArgs& args) {
        if (name == "namespace") {
            JsonObject obj;
            for (const auto& [k, v] : args.kw) obj[k] = v.to_json_copy();
            return Value::make_ns(std::move(obj));
        }
        if (name == "raise_exception") {
            throw JinjaError(!args.pos.empty() ? args.pos[0].to_string() : "Template raised exception");
        }
        if (name == "len") {
            return args.pos.empty() ? Value::from_json(JsonValue(int64_t{0}))
                                    : apply_filter(args.pos[0], "length", {});
        }
        if (name == "range") {
            int64_t start = 0, stop = 0, step = 1;
            if (args.pos.size() == 1) stop = args.pos[0].json.as_int();
            else if (args.pos.size() >= 2) {
                start = args.pos[0].json.as_int();
                stop = args.pos[1].json.as_int();
                if (args.pos.size() >= 3) step = args.pos[2].json.as_int();
            }
            if (step == 0) throw JinjaError("range() step cannot be zero");
            JsonArray out;
            for (int64_t x = start; step > 0 ? x < stop : x > stop; x += step) {
                env_.tick();
                out.emplace_back(x);
                if (out.size() > kMaxRangeLen) throw JinjaError("range() exceeded safety limit");
            }
            return Value::from_json(JsonValue(std::move(out)));
        }
        if (name == "strftime_now") {
            const std::string fmt = !args.pos.empty() ? args.pos[0].to_string() : "%Y-%m-%d";
            const auto now = std::time(nullptr);
            std::tm tm{};
#ifdef _WIN32
            localtime_s(&tm, &now);
#else
            localtime_r(&now, &tm);
#endif
            char buf[128];
            const size_t n = std::strftime(buf, sizeof(buf), fmt.c_str(), &tm);
            return Value::from_json(JsonValue(std::string(buf, n)));
        }
        throw JinjaError("Unknown function/macro in Jinja template: " + name);
    }

    Value call_macro(const MacroDef& m, const CallArgs& args) {
        if (env_.depth >= kMaxEvalDepth) throw JinjaError("Macro recursion limit exceeded in Jinja template");
        ++env_.depth;
        env_.scopes.emplace_back();
        for (size_t i = 0; i < m.params.size(); ++i) {
            if (i < args.pos.size()) env_.set_local(m.params[i], args.pos[i]);
            else if (auto kw = args.kw.find(m.params[i]); kw != args.kw.end()) env_.set_local(m.params[i], kw->second);
            else if (!m.default_exprs[i].empty()) env_.set_local(m.params[i], eval_expr(m.default_exprs[i], env_));
            else env_.set_local(m.params[i], Value::undef());
        }
        std::string rendered;
        exec_nodes(m.body, env_, rendered);
        env_.scopes.pop_back();
        --env_.depth;
        return Value::from_json(JsonValue(std::move(rendered)));
    }

    std::vector<Token> toks_;
    size_t pos_ = 0;
    Env& env_;
    bool eval_ = true;
    int expr_depth_ = 0;
};

Value eval_expr(std::string_view expr_src, Env& env) {
    ExprParser parser(lex_expr(expr_src), env);
    return parser.parse();
}

void exec_nodes(const NodeList& nodes, Env& env, std::string& out) {
    for (const auto& node : nodes) {
        env.tick();
        if (env.hit_break || env.hit_continue) return;
        switch (node->kind) {
            case Node::Kind::text:
                if (out.size() + node->text.size() > kMaxOutputBytes)
                    throw JinjaError("Jinja template output exceeded size limit");
                out += node->text;
                break;
            case Node::Kind::expr: {
                const auto s = eval_expr(node->expr, env).to_string();
                if (out.size() + s.size() > kMaxOutputBytes)
                    throw JinjaError("Jinja template output exceeded size limit");
                out += s;
                break;
            }
            case Node::Kind::set: {
                Value val;
                if (!node->branches.empty()) {
                    std::string captured;
                    exec_nodes(node->branches[0].body, env, captured);
                    val = Value::from_json(JsonValue(std::move(captured)));
                } else {
                    val = eval_expr(node->expr, env);
                }
                const auto dot = node->text.find('.');
                if (dot != std::string::npos) {
                    const std::string obj_name = node->text.substr(0, dot);
                    const std::string field_name = node->text.substr(dot + 1);
                    Value obj = env.lookup(obj_name);
                    if (obj.ns) (*obj.ns)[field_name] = val.to_json_copy();
                    else throw JinjaError("Cannot assign attribute on non-namespace: " + node->text);
                } else {
                    env.set_local(node->text, std::move(val));
                }
                break;
            }
            case Node::Kind::if_stmt: {
                bool ran = false;
                for (const auto& br : node->branches) {
                    if (eval_expr(br.cond, env).truthy()) {
                        exec_nodes(br.body, env, out);
                        ran = true;
                        break;
                    }
                }
                if (!ran && !node->else_body.empty()) exec_nodes(node->else_body, env, out);
                break;
            }
            case Node::Kind::for_stmt: {
                Value seq = eval_expr(node->expr, env);
                JsonArray items;
                if (seq.is_array()) items = seq.json.as_array();
                else if (seq.is_object()) {
                    for (const auto& [k, _] : seq.as_object()) items.emplace_back(k);
                } else if (seq.is_string()) {
                    for (char c : seq.json.as_string()) items.emplace_back(std::string(1, c));
                }
                if (items.empty()) {
                    if (!node->else_body.empty()) exec_nodes(node->else_body, env, out);
                    break;
                }
                const int64_t len = static_cast<int64_t>(items.size());
                for (int64_t i = 0; i < len; ++i) {
                    env.scopes.emplace_back();
                    JsonObject loop_obj{
                        {"index0", i}, {"index", i + 1},
                        {"revindex", len - i}, {"revindex0", len - i - 1},
                        {"first", i == 0}, {"last", i + 1 == len}, {"length", len}};
                    if (i > 0) loop_obj["previtem"] = items[static_cast<size_t>(i - 1)];
                    if (i + 1 < len) loop_obj["nextitem"] = items[static_cast<size_t>(i + 1)];
                    env.set_local("loop", Value::from_json(JsonValue(std::move(loop_obj))));
                    if (node->vars.size() == 1) {
                        env.set_local(node->vars[0], Value::from_json(items[static_cast<size_t>(i)]));
                    } else if (items[static_cast<size_t>(i)].is_array()) {
                        const auto& tup = items[static_cast<size_t>(i)].as_array();
                        for (size_t k = 0; k < node->vars.size(); ++k) {
                            env.set_local(node->vars[k], k < tup.size() ? Value::from_json(tup[k]) : Value::undef());
                        }
                    }
                    exec_nodes(node->branches[0].body, env, out);
                    env.scopes.pop_back();
                    if (env.hit_break) { env.hit_break = false; break; }
                    if (env.hit_continue) { env.hit_continue = false; continue; }
                }
                break;
            }
            case Node::Kind::macro:
                env.set_local(node->macro->name, Value::function(node->macro->name, node->macro.get()));
                break;
            case Node::Kind::break_stmt:
                env.hit_break = true;
                return;
            case Node::Kind::continue_stmt:
                env.hit_continue = true;
                return;
        }
    }
}

size_t estimate_json_work(const JsonValue& v, int depth = 0) {
    if (depth >= 32) return 1;
    if (v.is_string()) return std::max<size_t>(1, v.as_string().size() / 8);
    if (v.is_array()) {
        size_t total = 1;
        for (const auto& item : v.as_array()) {
            total += estimate_json_work(item, depth + 1);
            if (total >= kMaxEvalStepsCap) return kMaxEvalStepsCap;
        }
        return total;
    }
    if (v.is_object()) {
        size_t total = 1;
        for (const auto& [k, val] : v.as_object()) {
            total += 1 + estimate_json_work(val, depth + 1);
            if (total >= kMaxEvalStepsCap) return kMaxEvalStepsCap;
        }
        return total;
    }
    return 1;
}

}  // namespace

std::string render_jinja_template(std::string_view source, const JsonObject& context) {
    const auto parts = tokenize_template(source);
    size_t idx = 0;
    const auto ast = parse_nodes(parts, idx, {});
    Env env;
    size_t work = source.size();
    for (const auto& [k, v] : context) {
        work += estimate_json_work(v);
        if (work >= kMaxEvalStepsCap) break;
    }
    const size_t scaled = work > kMaxEvalStepsCap / 64 ? kMaxEvalStepsCap : work * 64;
    env.max_steps = std::clamp(scaled, kMinEvalSteps, kMaxEvalStepsCap);
    env.scopes.emplace_back();
    for (const char* name : {"namespace", "raise_exception", "len", "range", "strftime_now"})
        env.set_local(name, Value::function(name));
    for (const auto& [k, v] : context) env.set_local(k, Value::from_json(v));
    std::string out;
    exec_nodes(ast, env, out);
    return out;
}

}  // namespace fusionrt::agent
