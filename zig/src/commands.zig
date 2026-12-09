const std = @import("std");
const ju = @import("jsonutil.zig");
const text_mod = @import("text.zig");
const frequency_mod = @import("frequency.zig");
const segment_mod = @import("segment.zig");
const spacetime_mod = @import("spacetime.zig");
const prompt_mod = @import("prompt.zig");
const test_runner = @import("test_runner.zig");

const Allocator = std.mem.Allocator;
const Value = ju.Value;

pub const supported_commands = [_][]const u8{
    "ping",            "text.offsets",        "frequency.add", "segment",       "segmentation",
    "spacetime.guard", "direction.transform", "six.validate",  "prompt.render", "test.run",
};

fn frequencyPolicyName(ctx: *ju.Context, value: ?Value, path: []const u8) ![]const u8 {
    const actual = value orelse return "error";
    return switch (actual) {
        .null => "error",
        .string => |text| text,
        else => ctx.fail("POLICY_INVALID", "on_overflow 只支持 error 或 saturate", path),
    };
}

/// Resolve canonical on_overflow and its legacy policy alias without changing
/// the lower-level frequency implementation.  Null means the default.
fn normalizedFrequencyPayload(ctx: *ju.Context, allocator: Allocator, payload: Value) !Value {
    const object = try ju.requireObject(ctx, payload, "/payload");
    const on_overflow_value = object.get("on_overflow");
    const policy_value = object.get("policy");
    if (on_overflow_value == null and policy_value == null) return payload;

    const canonical_policy = try frequencyPolicyName(ctx, on_overflow_value, "/payload/on_overflow");
    const legacy_policy = try frequencyPolicyName(ctx, policy_value, "/payload/policy");
    for ([_]struct { name: []const u8, path: []const u8 }{
        .{ .name = canonical_policy, .path = "/payload/on_overflow" },
        .{ .name = legacy_policy, .path = "/payload/policy" },
    }) |item| {
        if (!std.mem.eql(u8, item.name, "error") and !std.mem.eql(u8, item.name, "saturate")) {
            return ctx.fail("POLICY_INVALID", "on_overflow 只支持 error 或 saturate", item.path);
        }
    }
    if (on_overflow_value != null and policy_value != null and
        !std.mem.eql(u8, canonical_policy, legacy_policy))
    {
        return ctx.fail("CONFIG_ALIAS_CONFLICT", "on_overflow 与 policy 指定了不同溢出策略", "/payload/on_overflow");
    }

    var normalized = object;
    try ju.put(allocator, &normalized, "on_overflow", ju.string(if (on_overflow_value != null) canonical_policy else legacy_policy));
    return .{ .object = normalized };
}

/// Dispatch a command name to its deterministic implementation.
pub fn dispatch(ctx: *ju.Context, allocator: Allocator, command: []const u8, payload: Value) anyerror!Value {
    if (std.mem.eql(u8, command, "ping")) {
        var result = ju.Object.empty;
        try ju.put(allocator, &result, "pong", ju.boolean(true));
        try ju.put(allocator, &result, "runtime", ju.string("zig"));
        try ju.put(allocator, &result, "zig_version", ju.string("0.17.1"));
        try ju.put(allocator, &result, "json", ju.string("std.json"));
        try ju.put(allocator, &result, "third_party", ju.boolean(false));
        try ju.put(allocator, &result, "supported_commands", blk: {
            var array = ju.Array.init(allocator);
            for (supported_commands) |name| try array.append(ju.string(name));
            break :blk .{ .array = array };
        });
        return .{ .object = result };
    }
    if (std.mem.eql(u8, command, "text.offsets")) return text_mod.offsetsCommand(ctx, allocator, payload);
    if (std.mem.eql(u8, command, "frequency.add")) {
        const normalized = try normalizedFrequencyPayload(ctx, allocator, payload);
        return frequency_mod.addCommand(ctx, allocator, normalized);
    }
    if (std.mem.eql(u8, command, "segment") or std.mem.eql(u8, command, "segmentation")) return segment_mod.segmentCommand(ctx, allocator, payload);
    if (std.mem.eql(u8, command, "spacetime.guard")) return spacetime_mod.guardCommand(ctx, allocator, payload);
    if (std.mem.eql(u8, command, "direction.transform")) return spacetime_mod.directionTransformCommand(ctx, allocator, payload);
    if (std.mem.eql(u8, command, "six.validate")) return spacetime_mod.sixValidateCommand(ctx, allocator, payload);
    if (std.mem.eql(u8, command, "prompt.render")) return prompt_mod.renderCommand(ctx, allocator, payload);
    if (std.mem.eql(u8, command, "test.run")) return test_runner.run(ctx, allocator, payload);
    return ctx.fail("COMMAND_UNKNOWN", "不支持的命令；使用 ping 查询 supported_commands", "/command");
}

/// Handle a parsed request object and produce a complete success/error envelope.
pub fn handleRequest(ctx: *ju.Context, allocator: Allocator, request: Value) !Value {
    const object = try ju.requireObject(ctx, request, "");
    const schema_version = object.get("schema_version");
    if (schema_version) |version| {
        if (version != .string or !std.mem.eql(u8, version.string, ju.SCHEMA_VERSION)) {
            return ctx.fail("SCHEMA_VERSION_UNSUPPORTED", "仅支持字符串 schema_version=1.0.0", "/schema_version");
        }
    }
    const id = if (object.get("id")) |value| switch (value) {
        .string => |text| text,
        .integer => |number| try std.fmt.allocPrint(allocator, "{d}", .{number}),
        else => "",
    } else "";
    const command = try ju.requireString(ctx, object, "command", "/command");
    const payload = object.get("payload") orelse Value{ .object = ju.Object.empty };
    const result = dispatch(ctx, allocator, command, payload) catch |err| switch (err) {
        error.Api => return ju.errorEnvelope(allocator, id, ctx.api_error.?),
        else => return err,
    };
    return ju.successEnvelope(allocator, command, id, result);
}
