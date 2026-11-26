// api_native_tools_test.cpp — CPU-only direct tests for the native
// /v1/responses Codex tool protocol mapping (responses_tools.h).
//
// Compiles as a standalone host binary; no main.cpp, engine, or GPU.
//
//   clang++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror -Isrc/api \
//           -Ithird_party tools/api_native_tools_test.cpp -o build/api_native_tools_test
//
// Covers: two namespaces with the same child name, replay-history roundtrip,
// freeform custom tools with newline/quote/backslash and an e+U+0301
// combining mark, tool_choice mapping, nested namespace custom tools (with a
// namespace-qualified canonical name and Unicode history) and loud failures on
// malformed declarations, conflicts, or custom arguments. Assertions verify
// the actual generated canonical JSON, not just the in-memory map tables.
#include "responses_tools.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using responses_tools::json;

namespace {

void check(bool ok, const char* name) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", name);
        std::exit(1);
    }
    std::printf("PASS %s\n", name);
}

json tool_function(const std::string& name) {
    return json{{"type", "function"},
                {"function",
                 {{"name", name},
                  {"description", "does " + name},
                  {"parameters", {{"type", "object"}}}}}};
}

std::vector<std::string> canonical_names(const json& canonical) {
    std::vector<std::string> result;
    for (const auto& tool : canonical)
        if (tool.contains("function") && tool["function"].is_object() &&
            tool["function"].contains("name") && tool["function"]["name"].is_string())
            result.push_back(tool["function"]["name"].get<std::string>());
    return result;
}

const json* find_canonical(const json& canonical, const std::string& qualified) {
    for (const auto& tool : canonical)
        if (tool.contains("function") && tool["function"].is_object() &&
            tool["function"].contains("name") &&
            tool["function"]["name"] == qualified)
            return &tool["function"];
    return nullptr;
}

}  // namespace

int main() {
    std::string err;

    // A plain function, two namespaces that share the child name, a nested
    // namespace, and a freeform custom tool.
    json raw_tools = json::array({
        json{{"type", "function"},
             {"function",
              {{"name", "read_file"},
               {"parameters", {{"type", "object"}}}}}},
        json{{"type", "namespace"},
             {"name", "functions"},
             {"tools",
              json::array({tool_function("exec_command"),
                           tool_function("write_file")})}},
        json{{"type", "namespace"},
             {"name", "shell"},
             {"tools",
              json::array({tool_function("exec_command"),
                           tool_function("read_file")})}},
        json{{"type", "namespace"},
             {"name", "perf"},
             {"tools",
              json::array({json{{"type", "namespace"},
                                {"name", "inner"},
                                {"tools", json::array({tool_function("bench")})}}})}},
        json{{"type", "custom"},
             {"name", "apply_patch"},
             {"description",
              "Freeform apply_patch (keep this description)"}},
        json{{"type", "custom"}, {"name", "exec"}},
    });
    raw_tools.push_back(json::parse(
        R"({"type":"namespace","name":"plugins","tools":)" 
        R"([{"type":"custom","name":"apply_patch",)" 
        R"("description":"freeform apply_patch inside plugins"}]})"));

    json canonical;
    responses_tools::ToolMap map;
    check(map.build(&raw_tools, &canonical, &err), "build mixed tools");
    check(canonical.is_array() && canonical.size() == 9, "canonical tool count");

    // Same-name child in both namespaces stays distinct and namespaced.
    const responses_tools::Origin* fns = map.find("functions.exec_command");
    const responses_tools::Origin* shl = map.find("shell.exec_command");
    check(fns != nullptr && shl != nullptr, "both namespaced exec_command present");
    check(fns->kind == responses_tools::Kind::Namespace &&
              fns->namespace_name == "functions" && fns->name == "exec_command",
          "functions ns split");
    check(shl->namespace_name == "shell" && shl->name == "exec_command",
          "shell ns split");

    // The plain tool and the shell read_file are different backend names.
    const responses_tools::Origin* plain_read = map.find("read_file");
    const responses_tools::Origin* shell_read = map.find("shell.read_file");
    check(plain_read != nullptr && plain_read->kind == responses_tools::Kind::Plain,
          "plain read_file passes through");
    check(shell_read != nullptr && shell_read->namespace_name == "shell",
          "shell read_file separate from plain read_file");

    // Nested namespace maps to a dotted qualified name and restores both parts.
    const responses_tools::Origin* nested = map.find("perf.inner.bench");
    check(nested != nullptr && nested->namespace_name == "perf.inner" &&
              nested->name == "bench",
          "nested namespace split");

    // Custom tools keep their own name and the synthesized input schema.
    const responses_tools::Origin* patch = map.find("apply_patch");
    check(patch != nullptr && patch->custom(), "custom apply_patch classified");
    const json* patch_fn = nullptr;
    for (const auto& tool : canonical)
        if (tool.contains("function") && tool["function"]["name"] == "apply_patch") {
            patch_fn = &tool["function"];
            break;
        }
    check(patch_fn != nullptr, "custom apply_patch in canonical tools");
    check((*patch_fn)["name"] == "apply_patch" &&
              (*patch_fn)["description"] ==
                  "Freeform apply_patch (keep this description)",
          "custom description preserved");
    check((*patch_fn)["parameters"]["properties"]["input"]["type"] == "string" &&
              (*patch_fn)["parameters"]["required"][0] == "input",
          "custom input:string schema synthesized");
    const responses_tools::Origin* exec = map.find("exec");
    check(exec != nullptr && exec->custom() && exec->name == "exec",
          "custom exec classified");
    // Custom inside a namespace keeps the qualified backend name and splits
    // back into name + namespace on the wire side.
    const responses_tools::Origin* plugins_patch = map.find("plugins.apply_patch");
    check(plugins_patch != nullptr && plugins_patch->custom() &&
              plugins_patch->namespace_name == "plugins" &&
              plugins_patch->name == "apply_patch",
          "namespaced custom origin split");
    const json* plugins_fn = find_canonical(canonical, "plugins.apply_patch");
    check(plugins_fn != nullptr &&
              (*plugins_fn)["parameters"]["properties"]["input"]["type"] ==
                  "string",
          "namespaced custom canonical input schema");
    std::string nsq;
    check(map.wire_to_qualified("apply_patch", "plugins", &nsq, &err) &&
              nsq == "plugins.apply_patch",
          "namespaced custom wire map to qualified");

    // The review caught add_tool keeping the bare child name in the canonical
    // function definition. Every canonical function.name must be its
    // Origin-qualified name, and no bare child name may leak to the backend.
    const std::vector<std::string> cnames = canonical_names(canonical);
    check(cnames.size() == canonical.size(), "canonical every tool has name");
    check(std::find(cnames.begin(), cnames.end(), "exec_command") == cnames.end(),
          "no bare child name leaks into canonical");
    check(std::find(cnames.begin(), cnames.end(), "functions.exec_command") !=
                  cnames.end() &&
              std::find(cnames.begin(), cnames.end(), "shell.exec_command") !=
                  cnames.end(),
          "same-name namespace children qualified in canonical");
    check(std::find(cnames.begin(), cnames.end(), "perf.inner.bench") != cnames.end(),
          "nested namespace qualified in canonical");
    check(std::find(cnames.begin(), cnames.end(), "shell.read_file") != cnames.end(),
          "shell child separated from plain in canonical");
    check(std::find(cnames.begin(), cnames.end(), "read_file") != cnames.end(),
          "plain tool keeps bare name in canonical");
    check(std::find(cnames.begin(), cnames.end(), "apply_patch") != cnames.end() &&
              std::find(cnames.begin(), cnames.end(), "exec") != cnames.end(),
          "top-level custom keeps bare name in canonical");
    check(std::find(cnames.begin(), cnames.end(), "plugins.apply_patch") !=
              cnames.end(),
          "namespaced custom keeps qualified name in canonical");
    bool canonical_matches_origin = true;
    for (const auto& n : cnames) {
        const responses_tools::Origin* o = map.find(n);
        if (o == nullptr || o->qualified != n) canonical_matches_origin = false;
    }
    check(canonical_matches_origin, "canonical names all equal Origin qualified");

    // Wire name + namespace maps to the backend-qualified name and back.
    std::string qualified;
    check(map.wire_to_qualified("exec_command", "functions", &qualified, &err) &&
              qualified == "functions.exec_command",
          "wire ns map to qualified");
    check(map.wire_to_qualified("exec_command", "shell", &qualified, &err) &&
              qualified == "shell.exec_command",
          "same child name maps by its own namespace");
    check(map.wire_to_qualified("read_file", "", &qualified, &err) &&
              qualified == "read_file",
          "plain name passes through");
    check(!map.wire_to_qualified("ghost", "functions", &qualified, &err) &&
              err.find("unknown namespace tool") != std::string::npos,
          "undeclared namespace call fails loud");

    // Replay history: a function_call item with namespace roundtrips.
    json history = {{"type", "function_call"},
                    {"call_id", "call_1"},
                    {"name", "exec_command"},
                    {"namespace", "functions"},
                    {"arguments", "{\"cmd\":\"date\"}"}};
    json chat_call;
    check(map.item_to_chat_call(history, &chat_call, &err), "history maps");
    check(chat_call["function"]["name"] == "functions.exec_command",
          "history name qualified");
    check(json::parse(chat_call["function"]["arguments"].get<std::string>())["cmd"] ==
              "date",
          "history arguments preserved");
    const responses_tools::Origin* back = map.find(chat_call["function"]["name"]);
    check(back != nullptr && back->name == "exec_command" &&
              back->namespace_name == "functions",
          "history roundtrip keeps namespace");

    // Plain history without a namespace field stays verbatim.
    json plain_history = {{"type", "function_call"},
                          {"call_id", "call_2"},
                          {"name", "read_file"},
                          {"arguments", "{}"}};
    json plain_chat;
    check(map.item_to_chat_call(plain_history, &plain_chat, &err) &&
              plain_chat["function"]["name"] == "read_file",
          "un-namespaced history unchanged");

    // Freeform custom history wraps the raw input under {"input": ...}.
    const std::string raw = "line1\n\"quote\"\\ and e";
    std::string raw_input = raw;
    raw_input.append("\xCC\x81");  // U+0301 combining acute, exact UTF-8 bytes
    json custom_history = {{"type", "custom_tool_call"},
                           {"call_id", "call_3"},
                           {"name", "apply_patch"},
                           {"input", raw_input}};
    json custom_chat;
    check(map.item_to_chat_call(custom_history, &custom_chat, &err),
          "custom history maps");
    check(custom_chat["function"]["name"] == "apply_patch",
          "custom history keeps name");
    check(custom_chat["function"]["arguments"]["input"].get<std::string>() == raw_input,
          "custom history preserves exact raw input bytes");

    // Namespaced custom history roundtrips to the qualified backend name with
    // the same raw Unicode input.
    json ns_custom_history = {{"type", "custom_tool_call"},
                              {"call_id", "call_4"},
                              {"name", "apply_patch"},
                              {"namespace", "plugins"},
                              {"input", raw_input}};
    json ns_custom_chat;
    check(map.item_to_chat_call(ns_custom_history, &ns_custom_chat, &err),
          "namespaced custom history maps");
    check(ns_custom_chat["function"]["name"] == "plugins.apply_patch",
          "namespaced custom history name qualified");
    check(ns_custom_chat["function"]["arguments"]["input"].get<std::string>() ==
              raw_input,
          "namespaced custom history preserves exact raw input bytes");

    // Historical tools remain replayable when the current turn offers none.
    // Current named choices still require a declared namespace tool.
    responses_tools::ToolMap history_only;
    json no_tools;
    check(history_only.build(nullptr, &no_tools, &err) && no_tools.empty(),
          "absent current catalog builds");
    json old_function;
    check(history_only.item_to_chat_call(history, &old_function, &err) &&
              old_function["function"]["name"] == "functions.exec_command" &&
              old_function["id"] == "call_1",
          "historical namespaced function without current declaration");
    check(old_function["function"]["arguments"] == history["arguments"],
          "historical function arguments stay verbatim");
    json old_custom;
    check(history_only.item_to_chat_call(ns_custom_history, &old_custom, &err) &&
              old_custom["function"]["name"] == "plugins.apply_patch" &&
              old_custom["id"] == "call_4",
          "historical namespaced custom without current declaration");
    check(old_custom["function"]["arguments"]["input"].get<std::string>() ==
              raw_input,
          "historical custom Unicode stays byte-exact without a catalog");
    json unavailable_choice = {{"type", "function"},
                               {"name", "exec_command"},
                               {"namespace", "functions"}};
    json rejected_choice;
    check(!history_only.normalize_tool_choice(&unavailable_choice,
                                              &rejected_choice, &err),
          "undeclared current named namespace choice still rejected");
    json malformed_history = history;
    malformed_history["namespace"] = false;
    check(!history_only.item_to_chat_call(malformed_history, &old_function, &err),
          "historical namespace must remain a string");
    malformed_history["namespace"] = "";
    check(!history_only.item_to_chat_call(malformed_history, &old_function, &err),
          "historical namespace must remain non-empty");

    // Generating the custom call's arguments and extracting it back must be
    // byte-identical for newline, quote, backslash, and e+U+0301.
    json call_args = {{"input", raw_input}};
    std::string assembled = call_args.dump();
    std::string extracted;
    check(responses_tools::extract_custom_input(assembled, &extracted, &err) &&
              extracted == raw_input,
          "freeform raw input roundtrips exactly");

    // A JSON shell must never be accepted as raw input.
    std::string garbage;
    check(!responses_tools::extract_custom_input("{}", &garbage, &err) &&
              err.find("\"input\"") != std::string::npos,
          "empty object custom args rejected");
    check(!responses_tools::extract_custom_input("{\"foo\":\"x\"}", &garbage, &err),
          "missing input field rejected");
    check(!responses_tools::extract_custom_input("{\"input\":123}", &garbage, &err),
          "non-string input rejected");
    check(!responses_tools::extract_custom_input("\"raw text\"", &garbage, &err) &&
              err.find("JSON object") != std::string::npos,
          "bare string custom args rejected");
    check(!responses_tools::extract_custom_input("{oops", &garbage, &err),
          "malformed JSON custom args rejected");

    // tool_choice: strings pass through; named choices map to the backend.
    json auto_choice = "auto";
    json out;
    check(map.normalize_tool_choice(&auto_choice, &out, &err) && out == "auto",
          "string tool_choice passes through");
    json named_ns = {{"type", "tool"},
                     {"name", "exec_command"},
                     {"namespace", "shell"}};
    check(map.normalize_tool_choice(&named_ns, &out, &err) &&
              out["function"]["name"] == "shell.exec_command",
          "named tool_choice with namespace maps");
    json named_qualified = {{"type", "function"}, {"name", "functions.exec_command"}};
    check(map.normalize_tool_choice(&named_qualified, &out, &err) &&
              out["function"]["name"] == "functions.exec_command",
          "pre-qualified tool_choice passes through");
    json custom_choice = {{"type", "tool"}, {"name", "apply_patch"}};
    check(map.normalize_tool_choice(&custom_choice, &out, &err) &&
              out["function"]["name"] == "apply_patch",
          "top-level custom named choice maps");
    json bad_ns = {{"type", "tool"}, {"name", "ghost"}, {"namespace", "shell"}};
    check(!map.normalize_tool_choice(&bad_ns, &out, &err),
          "unknown named namespace choice rejected");

    // Malformed declarations fail loudly.
    err.clear();
    json canonical2;
    responses_tools::ToolMap map2;
    json no_ns_name = json::array(
        {json{{"type", "namespace"},
              {"tools", json::array({tool_function("x")})}}});
    check(!map2.build(&no_ns_name, &canonical2, &err) &&
              err.find("namespace") != std::string::npos &&
                  err.find("name") != std::string::npos,
          "namespace without a name rejected");
    err.clear();
    json ns_bad_tools = json::array(
        {json{{"type", "namespace"},
              {"name", "functions"},
              {"tools", "not-an-array"}}});
    check(!map2.build(&ns_bad_tools, &canonical2, &err) &&
              err.find("must be an array") != std::string::npos,
          "namespace tools must be an array");
    err.clear();
    json no_custom_name = json::array({json{{"type", "custom"}}});
    check(!map2.build(&no_custom_name, &canonical2, &err) &&
              err.find("custom") != std::string::npos &&
                  err.find("name") != std::string::npos,
          "custom without a name rejected");

    // A plain function whose name collides with a flattened namespace child
    // must not silently collapse onto the same backend call.
    err.clear();
    json colliding = json::array({
        json{{"type", "namespace"},
             {"name", "functions"},
             {"tools", json::array({tool_function("exec_command")})}},
        tool_function("functions.exec_command"),
    });
    responses_tools::ToolMap map3;
    check(!map3.build(&colliding, &canonical2, &err) &&
              err.find("collide on backend name") != std::string::npos,
          "qualified-name collision rejected");

    // custom -> function conflict both ways on the same backend name.
    err.clear();
    json custom_then_function = json::array({
        json{{"type", "custom"}, {"name", "patch"}},
        json{{"type", "function"},
             {"function",
              {{"name", "patch"},
               {"parameters", json{{"type", "object"}}}}}},
    });
    responses_tools::ToolMap map_cf;
    check(!map_cf.build(&custom_then_function, &canonical2, &err) &&
              err.find("collide on backend name") != std::string::npos,
          "custom then function collision rejected");
    err.clear();
    json function_then_custom = json::array({
        json{{"type", "function"},
             {"function",
              {{"name", "patch"},
               {"parameters", json{{"type", "object"}}}}}},
        json{{"type", "custom"}, {"name", "patch"}},
    });
    responses_tools::ToolMap map_fc;
    check(!map_fc.build(&function_then_custom, &canonical2, &err) &&
              err.find("collide on backend name") != std::string::npos,
          "function then custom collision rejected");
    err.clear();
    json ns_custom_vs_plain = json::array({
        json{{"type", "namespace"},
             {"name", "plugins"},
             {"tools",
              json::array({json{{"type", "custom"}, {"name", "apply_patch"}}})}},
        json{{"type", "function"},
             {"function",
              {{"name", "plugins.apply_patch"},
               {"parameters", json{{"type", "object"}}}}}},
    });
    responses_tools::ToolMap map_ncp;
    check(!map_ncp.build(&ns_custom_vs_plain, &canonical2, &err) &&
              err.find("collide on backend name") != std::string::npos,
          "namespaced custom vs dotted plain function collision rejected");

    // Custom inside a nested (namespace-in-namespace) tree.
    err.clear();
    json nested_custom = json::array({json::parse(
        R"({"type":"namespace","name":"ui","tools":[)" 
        R"({"type":"namespace","name":"edit","tools":[)" 
        R"({"type":"custom","name":"apply","description":"nested custom"}]}]})")});
    json nested_canonical;
    responses_tools::ToolMap map_nested;
    check(map_nested.build(&nested_custom, &nested_canonical, &err),
          "nested namespace custom builds");
    const responses_tools::Origin* nested_custom_o =
        map_nested.find("ui.edit.apply");
    check(nested_custom_o != nullptr && nested_custom_o->custom() &&
              nested_custom_o->namespace_name == "ui.edit" &&
              nested_custom_o->name == "apply",
          "nested namespace custom origin split");
    check(find_canonical(nested_canonical, "ui.edit.apply") != nullptr,
          "nested namespace custom canonical qualified");
    json nested_hist = {{"type", "custom_tool_call"},
                        {"call_id", "call_5"},
                        {"name", "apply"},
                        {"namespace", "ui.edit"},
                        {"input", raw_input}};
    json nested_hist_chat;
    check(map_nested.item_to_chat_call(nested_hist, &nested_hist_chat, &err) &&
              nested_hist_chat["function"]["name"] == "ui.edit.apply" &&
              nested_hist_chat["function"]["arguments"]["input"]
                      .get<std::string>() == raw_input,
          "nested custom history Unicode roundtrip");

    // Identical duplicate declarations stay idempotent.
    err.clear();
    json duplicate = json::array({
        json{{"type", "namespace"},
             {"name", "functions"},
             {"tools", json::array({tool_function("exec_command")})}},
        json{{"type", "namespace"},
             {"name", "functions"},
             {"tools", json::array({tool_function("exec_command")})}},
    });
    json canonical4;
    responses_tools::ToolMap map4;
    check(map4.build(&duplicate, &canonical4, &err) && canonical4.size() == 1,
          "identical duplicate declaration dedupes");

    std::printf("OK api_native_tools_test: %zu canonical tools (mixed)\n",
                canonical.size());
    return 0;
}
