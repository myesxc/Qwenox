// responses_tools.h — native /v1/responses Codex tool protocol mapping.
//
// Codex sends ChatGPT-backend-private tool declarations on the Responses wire:
// recursive `{"type":"namespace","name":...}` blocks and freeform
// `{"type":"custom","name":...}` tools. The Qwen template only understands
// flat OpenAI function tools, so this header owns a request-local translation
// layer used exclusively by the Responses handler:
//
//   * namespace children are flattened to one backend-unique qualified name
//     per function (e.g. `functions.exec_command`), and the wire
//     `namespace`/`name` pair is restored on every function_call item;
//   * custom freeform tools become a function with a single string `input`
//     parameter, and the output is restored to `custom_tool_call` items whose
//     `input` is the raw string parsed out of the assembled arguments
//     (never a JSON shell);
//   * named tool_choice entries use the current tool tables; replayed history
//     keeps its explicit namespace even if that tool is no longer available
//     in the current request.
//
// This file is a pure host helper (no main.cpp, engine, or http
// dependencies) so it can be unit-tested standalone.
#pragma once

#include <string>
#include <unordered_map>

#include <nlohmann/json.hpp>

namespace responses_tools {

using json = nlohmann::ordered_json;

enum class Kind { Plain, Namespace, Custom };

// Where a backend-qualified function name came from.
struct Origin {
    Kind kind = Kind::Plain;
    std::string namespace_name;  // wire `namespace` field (only Namespace)
    std::string name;            // wire `name` field (== qualified for Plain/Custom)
    std::string qualified;       // backend-unique function name

    bool custom() const { return kind == Kind::Custom; }
};

class ToolMap {
  public:
    // Flatten the raw Responses `tools` array into the backend's canonical
    // function tools and build the request-local name tables. Malformed
    // declarations or a qualified-name collision fail with a clear error.
    bool build(const json* raw_tools, json* canonical, std::string* error);

    // Declared origin for a backend-qualified name (nullptr when undeclared).
    const Origin* find(const std::string& qualified) const;

    // Map a wire function_call name (with an optional namespace field) to the
    // backend-qualified name. A plain name (no namespace) passes through;
    // an undeclared namespace tool fails loud instead of guessing.
    bool wire_to_qualified(const std::string& name, const std::string& ns,
                           std::string* qualified, std::string* error) const;

    // Normalize a Responses tool_choice into the backend form consumed by
    // toolparse::parse_tool_choice (string, or {"function":{name}}).
    bool normalize_tool_choice(const json* raw_choice, json* out,
                               std::string* error) const;

    // Map replayed Responses input items (function_call/custom_tool_call) to
    // the backend chat tool_calls object with a qualified function name.
    // Historical tools do not have to be declared in this request's tools.
    bool item_to_chat_call(const json& item, json* out, std::string* error) const;

  private:
    bool add_tool(const std::string& ns, const std::string& name,
                  const json& function, std::string* error);
    bool add_custom(const std::string& ns, const json& tool, std::string* error);
    bool walk_namespace(const std::string& ns, const json& children,
                        std::string* error);
    static bool normalize_function(const json& source, json* function,
                                   std::string* error);
    static std::string qualified_name(const std::string& ns,
                                      const std::string& name);

    std::unordered_map<std::string, Origin> by_qualified_;
    std::unordered_map<std::string, std::string> by_wire_;  // ns+\x1f+name -> qualified
    json canonical_ = json::array();

    static std::string wire_key(const std::string& ns, const std::string& name) {
        return ns + std::string(1, '\x1f') + name;
    }
};

// Raw freeform input out of a custom call's assembled arguments JSON
// ({"input":"<raw>"}). Any other shape fails loud so callers never wrap a
// JSON shell as the raw input.
bool extract_custom_input(const std::string& arguments, std::string* input,
                          std::string* error);

// ------------------------------------------------------------------ impl --

namespace {

bool json_str(const json& value, const std::string& what, std::string* out,
              std::string* error) {
    if (!value.is_string()) {
        *error = std::string(what) + " must be a string";
        return false;
    }
    *out = value.get<std::string>();
    if (out->empty()) {
        *error = std::string(what) + " must be a non-empty string";
        return false;
    }
    return true;
}

}  // namespace

inline std::string ToolMap::qualified_name(const std::string& ns,
                                           const std::string& name) {
    return ns.empty() ? name : ns + "." + name;
}

inline bool ToolMap::normalize_function(const json& source, json* function,
                                        std::string* error) {
    if (source.contains("function")) {
        if (!source["function"].is_object()) {
            *error = "function tools require a function object";
            return false;
        }
        *function = source["function"];
    } else {
        *function = json::object();
        for (const char* key : {"name", "description", "parameters", "strict"})
            if (source.contains(key)) (*function)[key] = source[key];
    }
    if (!function->contains("name") || !(*function)["name"].is_string() ||
        (*function)["name"].get_ref<const std::string&>().empty()) {
        *error = "function tools require a non-empty string name";
        return false;
    }
    if (function->contains("description") &&
        !(*function)["description"].is_string()) {
        *error = "function tool description must be a string";
        return false;
    }
    if (function->contains("parameters") &&
        !(*function)["parameters"].is_object()) {
        *error = "function tool parameters must be an object";
        return false;
    }
    if (function->contains("strict") && !(*function)["strict"].is_boolean()) {
        *error = "function tool strict must be a boolean";
        return false;
    }
    return true;
}

inline bool ToolMap::add_tool(const std::string& ns, const std::string& name,
                              const json& function, std::string* error) {
    const std::string qualified = qualified_name(ns, name);
    auto it = by_qualified_.find(qualified);
    if (it != by_qualified_.end()) {
        // A verbatim duplicate declaration (same namespace + name) is
        // idempotent; anything that would collapse two different wire tools
        // onto one backend name must fail loudly.
        if (!it->second.custom() && it->second.namespace_name == ns &&
            it->second.name == name)
            return true;
        *error = "tools collide on backend name \"" + qualified +
                 "\" after namespace flattening";
        return false;
    }
    Origin origin;
    origin.kind = ns.empty() ? Kind::Plain : Kind::Namespace;
    origin.namespace_name = ns;
    origin.name = name;
    origin.qualified = qualified;
    by_qualified_.emplace(qualified, std::move(origin));
    if (!ns.empty()) by_wire_.emplace(wire_key(ns, name), qualified);
    json backend_function = function;
    backend_function["name"] = qualified;
    canonical_.push_back(json{{"type", "function"}, {"function", std::move(backend_function)}});
    return true;
}

inline bool ToolMap::add_custom(const std::string& ns, const json& tool,
                                std::string* error) {
    std::string name;
    if (!tool.contains("name") || !json_str(tool["name"], "custom tool name",
                                            &name, error)) {
        if (error->empty()) *error = "custom tools require a string name";
        return false;
    }
    const std::string qualified = qualified_name(ns, name);
    auto it = by_qualified_.find(qualified);
    if (it != by_qualified_.end()) {
        if (it->second.kind == Kind::Custom && it->second.namespace_name == ns &&
            it->second.name == name) return true;  // idempotent
        *error = "tools collide on backend name \"" + qualified + "\"";
        return false;
    }
    Origin origin;
    origin.kind = Kind::Custom;
    origin.namespace_name = ns;
    origin.name = name;
    origin.qualified = qualified;
    by_qualified_.emplace(qualified, std::move(origin));
    if (!ns.empty()) by_wire_.emplace(wire_key(ns, name), qualified);
    json function = {{"name", qualified},
                     {"parameters",
                      {{"type", "object"},
                       {"properties", {{"input", {{"type", "string"}}}}},
                       {"required", json::array({"input"})}}}};
    if (tool.contains("description") && tool["description"].is_string())
        function["description"] = tool["description"];
    canonical_.push_back(json{{"type", "function"}, {"function", function}});
    return true;
}

inline bool ToolMap::walk_namespace(const std::string& ns,
                                    const json& children, std::string* error) {
    if (!children.is_array()) {
        *error = "namespace tools must be an array";
        return false;
    }
    for (const auto& child : children) {
        if (!child.is_object()) {
            *error = "namespace tools entries must be objects";
            return false;
        }
        if (child.contains("type") && child["type"].is_string()) {
            const std::string type = child["type"].get<std::string>();
            if (type == "function") {
                json function;
                if (!normalize_function(child, &function, error)) return false;
                const std::string name =
                    function["name"].get_ref<const std::string&>();
                if (!add_tool(ns, name, function, error)) return false;
            } else if (type == "namespace") {
                std::string nested;
                if (!child.contains("name") ||
                    !json_str(child["name"], "namespace name", &nested, error)) {
                    if (error->empty())
                        *error = "namespace tools require a string name";
                    return false;
                }
                const json* sub = nullptr;
                if (child.contains("tools")) sub = &child["tools"];
                else if (child.contains("functions")) sub = &child["functions"];
                if (sub == nullptr) continue;  // empty nested namespace
                if (!walk_namespace(qualified_name(ns, nested), *sub, error))
                    return false;
            } else if (type == "custom") {
                if (!add_custom(ns, child, error)) return false;
            }
            // Other explicit built-in types are ignored, matching the chat path.
        } else if (child.contains("name")) {
            json function;
            if (!normalize_function(child, &function, error)) return false;
            const std::string name =
                function["name"].get_ref<const std::string&>();
            if (!add_tool(ns, name, function, error)) return false;
        }
    }
    return true;
}

inline bool ToolMap::build(const json* raw_tools, json* canonical,
                           std::string* error) {
    canonical->clear();
    error->clear();
    by_qualified_.clear();
    by_wire_.clear();
    canonical_ = json::array();
    if (raw_tools == nullptr || raw_tools->is_null()) return true;
    if (!raw_tools->is_array()) {
        *error = "tools must be an array";
        return false;
    }
    for (const auto& tool : *raw_tools) {
        if (!tool.is_object()) {
            *error = "tool entries must be objects";
            return false;
        }
        if (!tool.contains("type") || !tool["type"].is_string()) {
            if (tool.contains("name")) {
                json function;
                if (!normalize_function(tool, &function, error)) return false;
                const std::string name =
                    function["name"].get_ref<const std::string&>();
                if (!add_tool("", name, function, error)) return false;
            } else {
                *error = "tool entries require a string type";
                return false;
            }
            continue;
        }
        const std::string type = tool["type"].get<std::string>();
        if (type == "function") {
            json function;
            if (!normalize_function(tool, &function, error)) return false;
            const std::string name =
                function["name"].get_ref<const std::string&>();
            if (!add_tool("", name, function, error)) return false;
        } else if (type == "namespace") {
            std::string ns;
            if (!tool.contains("name") ||
                !json_str(tool["name"], "namespace name", &ns, error)) {
                if (error->empty())
                    *error = "namespace tools require a string name";
                return false;
            }
            const json* nested = nullptr;
            if (tool.contains("tools")) nested = &tool["tools"];
            else if (tool.contains("functions")) nested = &tool["functions"];
            if (nested == nullptr) continue;  // empty namespace tolerated
            if (!walk_namespace(ns, *nested, error)) return false;
        } else if (type == "custom") {
            if (!add_custom("", tool, error)) return false;
        }
        // tool_search / web_search / computer and other built-ins are ignored.
    }
    *canonical = std::move(canonical_);
    canonical_ = json::array();
    return true;
}

inline const Origin* ToolMap::find(const std::string& qualified) const {
    const auto it = by_qualified_.find(qualified);
    return it == by_qualified_.end() ? nullptr : &it->second;
}

inline bool ToolMap::wire_to_qualified(const std::string& name,
                                       const std::string& ns,
                                       std::string* qualified,
                                       std::string* error) const {
    error->clear();
    if (ns.empty()) {
        *qualified = name;
        return true;
    }
    const auto it = by_wire_.find(wire_key(ns, name));
    if (it == by_wire_.end()) {
        *error = "unknown namespace tool \"" + ns + "." + name +
                 "\" in this request's tools";
        return false;
    }
    *qualified = it->second;
    return true;
}

inline bool ToolMap::normalize_tool_choice(const json* raw_choice, json* out,
                                           std::string* error) const {
    out->clear();
    error->clear();
    if (raw_choice == nullptr || raw_choice->is_null()) return true;
    if (raw_choice->is_string()) {
        *out = *raw_choice;
        return true;
    }
    if (!raw_choice->is_object()) {
        *error = "tool_choice must be a string or object";
        return false;
    }
    const json* function = raw_choice;
    if (raw_choice->contains("function")) function = &(*raw_choice)["function"];
    if (!function->is_object()) {
        *error = "named tool_choice requires a function object";
        return false;
    }
    std::string name;
    if (!function->contains("name") ||
        !json_str((*function)["name"], "named tool_choice function name",
                  &name, error)) {
        if (error->empty())
            *error = "named tool_choice requires a non-empty string name";
        return false;
    }
    std::string ns;
    if (raw_choice->contains("namespace")) {
        if (!(*raw_choice)["namespace"].is_string()) {
            *error = "tool_choice namespace must be a string";
            return false;
        }
        ns = (*raw_choice)["namespace"].get<std::string>();
    } else if (function->contains("namespace")) {
        if (!(*function)["namespace"].is_string()) {
            *error = "tool_choice namespace must be a string";
            return false;
        }
        ns = (*function)["namespace"].get<std::string>();
    }
    std::string qualified;
    if (!wire_to_qualified(name, ns, &qualified, error)) return false;
    *out = json{{"function", {{"name", std::move(qualified)}}}};
    return true;
}

inline bool ToolMap::item_to_chat_call(const json& item, json* out,
                                       std::string* error) const {
    error->clear();
    const std::string type =
        item.contains("type") && item["type"].is_string()
            ? item["type"].get<std::string>()
            : std::string();
    const bool custom = type == "custom_tool_call";
    if (type != "function_call" && !custom) {
        *error = "tool items must be function_call or custom_tool_call";
        return false;
    }
    const json* call_id = nullptr;
    if (item.contains("call_id")) call_id = &item["call_id"];
    else if (item.contains("id")) call_id = &item["id"];
    if (call_id == nullptr || !call_id->is_string() ||
        call_id->get_ref<const std::string&>().empty()) {
        *error = type + " items require a string call_id";
        return false;
    }
    std::string name;
    if (!item.contains("name") ||
        !json_str(item["name"], type + " item name", &name, error)) {
        if (error->empty())
            *error = type + " items require a string name";
        return false;
    }
    json arguments = json("{}");
    if (custom) {
        if (item.contains("input") && !item["input"].is_null()) {
            if (!item["input"].is_string()) {
                *error = "custom_tool_call items require a string input";
                return false;
            }
            arguments = json{{"input", item["input"]}};
        }
    } else if (item.contains("arguments")) {
        arguments = item["arguments"];
    }
    if (item.contains("namespace")) {
        std::string ns;
        if (!json_str(item["namespace"], type + " item namespace", &ns,
                      error))
            return false;
        // History can outlive the currently available tools (for example,
        // a summary request without tools). Only named tool_choice requires
        // a matching current namespace declaration.
        const auto it = by_wire_.find(wire_key(ns, name));
        name = it == by_wire_.end() ? qualified_name(ns, name) : it->second;
    }
    *out = json{{"id", *call_id},
                {"type", "function"},
                {"function",
                 {{"name", std::move(name)}, {"arguments", std::move(arguments)}}}};
    return true;
}

inline bool extract_custom_input(const std::string& arguments,
                                 std::string* input, std::string* error) {
    *input = "";
    error->clear();
    if (arguments.empty()) {
        *error = "custom tool call has no arguments";
        return false;
    }
    const json parsed = json::parse(arguments, nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
        *error = "custom tool call arguments must be a JSON object";
        return false;
    }
    const auto it = parsed.find("input");
    if (it == parsed.end() || !it->is_string()) {
        *error = "custom tool call arguments must contain a string \"input\" field";
        return false;
    }
    *input = it->get<std::string>();
    return true;
}

}  // namespace responses_tools
