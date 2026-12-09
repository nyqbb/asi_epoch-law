const std = @import("std");
const ju = @import("jsonutil.zig");
const commands = @import("commands.zig");

const Allocator = std.mem.Allocator;
const Value = ju.Value;

const builtin_cases =
    \\[
    \\ {"name":"ping","command":"ping","payload":{},"expect":{"pong":true}},
    \\ {"name":"unicode-offsets","command":"text.offsets","payload":{"text":"A汉😀","start":1,"end":3},"expect":{"text_length":3,"span":{"text":"汉😀","utf8_start":1,"utf8_end":8}}},
    \\ {"name":"frequency-add","command":"frequency.add","payload":{"current":"9007199254740993","increment":2},"expect":{"updated_frequency":"9007199254740995"}},
    \\ {"name":"segment-symbols","command":"segment","payload":{"text":"苹果、香蕉。","dictionary":[{"key":"苹果","frequency":10},{"key":"香蕉","frequency":9}]},"expect":{"text_length":6}},
    \\ {"name":"segment-no-cross-symbol","command":"segment","payload":{"text":"A/B","dictionary":[{"key":"A/B","frequency":100},{"key":"A","frequency":1},{"key":"B","frequency":1}]},"expect":{"tokens":[{"text":"A","origin":"dictionary"},{"text":"/","origin":"symbol","is_symbol":true,"cut":true,"pos":"标点"},{"text":"B","origin":"dictionary"}]}},
    \\ {"name":"segment-unknown-boundaries","command":"segment","payload":{"text":"甲乙 已知丙丁","profile":{"unknown_mode":"run"},"dictionary":[{"key":"已知","frequency":5}]},"expect":{"tokens":[{"text":"甲乙","origin":"unknown_run","unknown":true},{"text":" ","origin":"single_char","is_whitespace":true},{"text":"已知","origin":"dictionary"},{"text":"丙丁","origin":"unknown_run","unknown":true}]}},
    \\ {"name":"segment-new-word-stable-id","command":"segment","payload":{"text":"甲乙，甲乙 丙","profile":{"unknown_mode":"run"}},"expect":{"new_word_candidates":[{"candidate_id":"nwc-f73ab1f5c2b9542c9cea7959","text":"甲乙","count":2,"first_start":0,"last_end":5,"status":"pending_review","automatically_activated":false,"effect":"append.candidate"}]}},
    \\ {"name":"segment-rule-hit","command":"segment","payload":{"text":"？","rules":{"layers":[{"layer":3,"rules":[{"rule_id":"q-cut","conditions":[{"op":"char_in","values":["？"]}],"actions":[{"op":"cut"}],"stop_on_match":true}]}]}},"expect":{"tokens":[{"text":"？","origin":"symbol","cut":true}],"rule_hits":[{"rule_id":"q-cut","start":0,"end":1,"stop_on_match":true}]}},
    \\ {"name":"segment-reject-action","command":"segment","payload":{"text":"甲","rules":{"layers":[{"layer":1,"rules":[{"rule_id":"bad","actions":[{"op":"run_arbitrary_script"}]}]}]}},"expect_error":"RULE_SET_INVALID"},
    \\ {"name":"direction","command":"direction.transform","payload":{"direction":"上","coordinates":[0,0]},"expect":{"new_coordinates":[0,1]}},
    \\ {"name":"six-missing","command":"six.validate","payload":{"unit":{"time_base":null}},"expect":{"element_count":6,"units":[{"status":"partial"}]}},
    \\ {"name":"spec-required","command":"spacetime.guard","payload":{"a":{"time":{"dimension":1},"space":{"dimension":2}},"b":{"time":{"dimension":1},"space":{"dimension":3}}},"expect_error":"CROSS_DIMENSION_TARGET_REQUIRED"}
    \\]
;

fn jsonEqual(expected: Value, actual: Value) bool {
    return switch (expected) {
        .null => actual == .null,
        .bool => |value| actual == .bool and actual.bool == value,
        .integer => |value| switch (actual) {
            .integer => actual.integer == value,
            .number_string, .string => blk: {
                var buffer: [32]u8 = undefined;
                const expected_text = std.fmt.bufPrint(&buffer, "{d}", .{value}) catch break :blk false;
                break :blk std.mem.eql(u8, actual.string, expected_text);
            },
            else => false,
        },
        .number_string, .string => |value| actual == .string and std.mem.eql(u8, actual.string, value),
        .float => |value| actual == .float and actual.float == value,
        .array => |array| blk: {
            if (actual != .array or actual.array.items.len != array.items.len) break :blk false;
            for (array.items, actual.array.items) |left, right| if (!jsonEqual(left, right)) break :blk false;
            break :blk true;
        },
        .object => |object| blk: {
            if (actual != .object) break :blk false;
            var it = object.iterator();
            while (it.next()) |entry| {
                const child = actual.object.get(entry.key_ptr.*) orelse break :blk false;
                if (!jsonEqual(entry.value_ptr.*, child)) break :blk false;
            }
            break :blk true;
        },
    };
}

/// Execute explicit deterministic cases, or a small built-in smoke suite when omitted.
pub fn run(ctx: *ju.Context, allocator: Allocator, payload: Value) !Value {
    const root = try ju.requireObject(ctx, payload, "/payload");
    var cases_value = root.get("cases");
    if (cases_value == null) {
        const parsed_builtin = ju.parse(allocator, builtin_cases) catch return ctx.fail("TEST_SUITE_INVALID", "内置测试向量无法解析", "/payload/cases");
        cases_value = parsed_builtin.value;
    }
    const cases = try ju.requireArray(ctx, cases_value, "/payload/cases");
    if (cases.items.len > 1000) return ctx.fail("LIMIT_EXCEEDED", "单次最多运行 1000 个 test.run 用例", "/payload/cases");

    var results = ju.Array.init(allocator);
    var passed: u64 = 0;
    var failed: u64 = 0;
    for (cases.items) |case_value| {
        const case = try ju.requireObject(ctx, case_value, "/payload/cases");
        const name = try ju.requireString(ctx, case, "name", "/payload/cases/name");
        const command = try ju.requireString(ctx, case, "command", "/payload/cases/command");
        if (std.mem.eql(u8, command, "test.run")) return ctx.fail("TEST_CASE_INVALID", "test.run 用例不得嵌套调用 test.run", "/payload/cases/command");
        const case_payload = case.get("payload") orelse Value{ .object = ju.Object.empty };
        ctx.api_error = null;
        var actual: ?Value = null;
        var error_code: ?[]const u8 = null;
        const outcome = commands.dispatch(ctx, allocator, command, case_payload);
        if (outcome) |value| {
            actual = value;
        } else |err| switch (err) {
            error.Api => error_code = if (ctx.api_error) |api_error| api_error.code else "API_ERROR",
            error.OutOfMemory => return error.OutOfMemory,
            else => error_code = "INTERNAL_ERROR",
        }

        var ok = false;
        var mismatch: ?Value = null;
        if (case.get("expect_error")) |expected_error| {
            const expected_code = switch (expected_error) {
                .string => |text| text,
                else => null,
            };
            ok = expected_code != null and error_code != null and std.mem.eql(u8, expected_code.?, error_code.?);
        } else if (case.get("expect")) |expected| {
            if (actual) |value| {
                ok = jsonEqual(expected, value);
                if (!ok) mismatch = value;
            }
        } else {
            ok = actual != null;
        }
        if (ok) passed += 1 else failed += 1;
        var item = ju.Object.empty;
        try ju.put(allocator, &item, "name", ju.string(name));
        try ju.put(allocator, &item, "command", ju.string(command));
        try ju.put(allocator, &item, "passed", ju.boolean(ok));
        if (error_code) |code| try ju.put(allocator, &item, "error_code", ju.string(code));
        if (mismatch) |value| try ju.put(allocator, &item, "actual", value);
        try results.append(.{ .object = item });
    }
    var result = ju.Object.empty;
    try ju.put(allocator, &result, "runner", ju.string("in_process_deterministic_v1"));
    try ju.put(allocator, &result, "total", ju.integer(cases.items.len));
    try ju.put(allocator, &result, "passed", try jsonCount(allocator, passed));
    try ju.put(allocator, &result, "failed", try jsonCount(allocator, failed));
    try ju.put(allocator, &result, "ok", ju.boolean(failed == 0));
    try ju.put(allocator, &result, "cases", .{ .array = results });
    try ju.put(allocator, &result, "scope", ju.string("only supplied/built-in deterministic command vectors; not the 154 parent tasks"));
    return .{ .object = result };
}

fn jsonCount(allocator: Allocator, value: u64) !Value {
    _ = allocator;
    return ju.integer(value);
}

test "json subset comparison" {
    var expected = ju.Object.empty;
    try expected.put(std.testing.allocator, "a", ju.integer(1));
    defer expected.deinit(std.testing.allocator);
    var actual = ju.Object.empty;
    try actual.put(std.testing.allocator, "a", ju.integer(1));
    try actual.put(std.testing.allocator, "b", ju.boolean(true));
    defer actual.deinit(std.testing.allocator);
    try std.testing.expect(jsonEqual(.{ .object = expected }, .{ .object = actual }));
}
