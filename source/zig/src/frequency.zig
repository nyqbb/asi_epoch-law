const std = @import("std");
const ju = @import("jsonutil.zig");

const Allocator = std.mem.Allocator;
const Value = ju.Value;

/// Result of an exact checked addition, optionally saturated at `maximum`.
pub const AddResult = struct {
    value: u64,
    saturated: bool,
};

/// Add two nonnegative uint64 values without wrapping.
pub fn checkedAdd(ctx: *ju.Context, current: u64, increment: u64, maximum: u64, policy: []const u8, path: []const u8) !AddResult {
    if (!std.mem.eql(u8, policy, "error") and !std.mem.eql(u8, policy, "saturate")) {
        return ctx.fail("POLICY_INVALID", "on_overflow 只支持 error 或 saturate", "/payload/on_overflow");
    }
    if (current > maximum or increment > maximum) {
        return ctx.fail("FREQUENCY_OUT_OF_RANGE", "current/increment 不得超过配置上限", path);
    }
    if (increment > maximum - current) {
        var details = ju.Object.empty;
        try ju.put(ctx.allocator, &details, "current", try ju.numberString(ctx.allocator, current));
        try ju.put(ctx.allocator, &details, "increment", try ju.numberString(ctx.allocator, increment));
        try ju.put(ctx.allocator, &details, "max", try ju.numberString(ctx.allocator, maximum));
        try ju.put(ctx.allocator, &details, "policy", ju.string(policy));
        if (std.mem.eql(u8, policy, "saturate")) {
            return .{ .value = maximum, .saturated = true };
        }
        if (!std.mem.eql(u8, policy, "error")) {
            return ctx.fail("POLICY_INVALID", "on_overflow 只支持 error 或 saturate", "/payload/on_overflow");
        }
        return ctx.failDetails("FREQUENCY_ADD_OVERFLOW", "词频累加超过允许上限", path, .{ .object = details });
    }
    return .{ .value = current + increment, .saturated = false };
}

/// Represent JSON-safe integers as numbers, larger uint64 values as decimal strings.
pub fn exactValue(allocator: Allocator, value: u64) !Value {
    if (value <= ju.MAX_SAFE_INTEGER) return ju.integer(value);
    return ju.numberString(allocator, value);
}

/// Implement `frequency.add` with exact integers or decimal strings.
pub fn addCommand(ctx: *ju.Context, allocator: Allocator, payload: Value) !Value {
    const object = try ju.requireObject(ctx, payload, "/payload");
    const current_value = object.get("current") orelse object.get("frequency") orelse
        return ctx.fail("FIELD_REQUIRED", "缺少 current/frequency", "/payload/current");
    const increment_value = object.get("increment") orelse object.get("delta") orelse
        return ctx.fail("FIELD_REQUIRED", "缺少 increment/delta", "/payload/increment");
    const current = try ju.u64Value(ctx, current_value, "/payload/current");
    const increment = try ju.u64Value(ctx, increment_value, "/payload/increment");
    const maximum = try ju.optionalU64(ctx, object, "maximum", "/payload/maximum", ju.UINT64_MAX);
    const policy = try ju.optionalString(ctx, object, "on_overflow", "error") orelse "error";
    if (!std.mem.eql(u8, policy, "error") and !std.mem.eql(u8, policy, "saturate")) {
        return ctx.fail("POLICY_INVALID", "on_overflow 只支持 error 或 saturate", "/payload/on_overflow");
    }

    const added = try checkedAdd(ctx, current, increment, maximum, policy, "/payload/current");
    var warnings = ju.Array.init(allocator);
    if (added.saturated) {
        var details = ju.Object.empty;
        try ju.put(allocator, &details, "current", try ju.numberString(allocator, current));
        try ju.put(allocator, &details, "increment", try ju.numberString(allocator, increment));
        try ju.put(allocator, &details, "max", try ju.numberString(allocator, maximum));
        try ju.put(allocator, &details, "policy", ju.string(policy));
        var warning = ju.Object.empty;
        try ju.put(allocator, &warning, "code", ju.string("FREQUENCY_SATURATED"));
        try ju.put(allocator, &warning, "path", ju.string("/payload/current"));
        try ju.put(allocator, &warning, "details", .{ .object = details });
        try warnings.append(.{ .object = warning });
    }

    var result = ju.Object.empty;
    try ju.put(allocator, &result, "frequency", try exactValue(allocator, added.value));
    try ju.put(allocator, &result, "current", try exactValue(allocator, current));
    try ju.put(allocator, &result, "increment", try exactValue(allocator, increment));
    try ju.put(allocator, &result, "updated_frequency", try exactValue(allocator, added.value));
    try ju.put(allocator, &result, "frequency_status", ju.string(if (added.saturated) "saturated" else "ok"));
    try ju.put(allocator, &result, "overflow_policy", ju.string(policy));
    try ju.put(allocator, &result, "warnings", .{ .array = warnings });
    return .{ .object = result };
}

test "frequency addition checks overflow before arithmetic" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var ctx = ju.Context{ .allocator = arena.allocator() };
    const result = try checkedAdd(&ctx, std.math.maxInt(u64), 0, std.math.maxInt(u64), "error", "/frequency");
    try std.testing.expectEqual(std.math.maxInt(u64), result.value);
    try std.testing.expectError(error.Api, checkedAdd(&ctx, std.math.maxInt(u64), 1, std.math.maxInt(u64), "error", "/frequency"));
    try std.testing.expectEqualStrings("FREQUENCY_ADD_OVERFLOW", ctx.api_error.?.code);
    const saturated = try checkedAdd(&ctx, std.math.maxInt(u64), 1, std.math.maxInt(u64), "saturate", "/frequency");
    try std.testing.expect(saturated.saturated);
}
