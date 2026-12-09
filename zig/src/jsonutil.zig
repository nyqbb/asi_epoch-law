const std = @import("std");

pub const Value = std.json.Value;
pub const Object = std.json.ObjectMap;
pub const Array = std.json.Array;
pub const Allocator = std.mem.Allocator;

pub const SCHEMA_VERSION = "1.0.0";
pub const MAX_SAFE_INTEGER: u64 = 9_007_199_254_740_991;
pub const UINT64_MAX: u64 = std.math.maxInt(u64);

/// Stable business error details retained separately from Zig error values.
pub const ApiError = struct {
    code: []const u8,
    message: []const u8,
    path: []const u8 = "",
    retryable: bool = false,
    missing: ?Value = null,
    details: ?Value = null,

    /// Convert this error into the documented `payload.error` object.
    pub fn toValue(self: ApiError, allocator: Allocator) !Value {
        var error_object = Object.empty;
        try put(allocator, &error_object, "code", string(self.code));
        try put(allocator, &error_object, "message", string(self.message));
        try put(allocator, &error_object, "path", string(self.path));
        try put(allocator, &error_object, "retryable", .{ .bool = self.retryable });
        try put(allocator, &error_object, "missing", self.missing orelse .{ .array = Array.init(allocator) });
        try put(allocator, &error_object, "details", self.details orelse objectValue());
        var payload = Object.empty;
        try put(allocator, &payload, "error", .{ .object = error_object });
        return .{ .object = payload };
    }
};

/// Per-request context carrying the exact stable error through error returns.
pub const Context = struct {
    allocator: Allocator,
    api_error: ?ApiError = null,

    /// Store an error and return the internal control-flow error.
    pub fn raise(self: *Context, api_error: ApiError) error{Api} {
        self.api_error = api_error;
        return error.Api;
    }

    /// Store a simple stable error at a JSON Pointer.
    pub fn fail(self: *Context, code: []const u8, message: []const u8, path: []const u8) error{Api} {
        return self.raise(.{ .code = code, .message = message, .path = path });
    }

    /// Store an error with deterministic structured details.
    pub fn failDetails(
        self: *Context,
        code: []const u8,
        message: []const u8,
        path: []const u8,
        details: Value,
    ) error{Api} {
        return self.raise(.{ .code = code, .message = message, .path = path, .details = details });
    }

    /// Raise `SPEC_REQUIRED` with the unresolved specification identifier.
    pub fn specRequired(self: *Context, specification: []const u8, path: []const u8) !noreturn {
        var details = Object.empty;
        try put(self.allocator, &details, "specification", string(specification));
        self.api_error = .{
            .code = "SPEC_REQUIRED",
            .message = "该能力依赖尚未形成或尚未确认的形式化规范",
            .path = path,
            .details = .{ .object = details },
        };
        return error.Api;
    }
};

/// Allocate and insert a JSON object member; duplicate insertion replaces it.
pub fn put(allocator: Allocator, object: *Object, key: []const u8, value: Value) !void {
    try object.put(allocator, key, value);
}

/// Create an empty JSON object value.
pub fn objectValue() Value {
    return .{ .object = Object.empty };
}

/// Create a JSON string value.
pub fn string(value: []const u8) Value {
    return .{ .string = value };
}

/// Create a JSON boolean value.
pub fn boolean(value: bool) Value {
    return .{ .bool = value };
}

/// Create a nonnegative JSON integer; caller guarantees signed i64 range.
pub fn integer(value: anytype) Value {
    return .{ .integer = @intCast(value) };
}

/// Create a decimal string for values that may exceed signed i64.
pub fn numberString(allocator: Allocator, value: u64) !Value {
    return .{ .string = try std.fmt.allocPrint(allocator, "{d}", .{value}) };
}

/// Build the common success envelope with kind `<command>.result`.
pub fn successEnvelope(allocator: Allocator, command: []const u8, id: []const u8, payload: Value) !Value {
    var envelope = Object.empty;
    try put(allocator, &envelope, "schema_version", string(SCHEMA_VERSION));
    try put(allocator, &envelope, "kind", .{ .string = try std.fmt.allocPrint(allocator, "{s}.result", .{command}) });
    try put(allocator, &envelope, "id", string(id));
    try put(allocator, &envelope, "payload", payload);
    try put(allocator, &envelope, "extensions", .{ .object = Object.empty });
    return .{ .object = envelope };
}

/// Build the common error envelope; the request ID is retained when available.
pub fn errorEnvelope(allocator: Allocator, id: []const u8, api_error: ApiError) !Value {
    var envelope = Object.empty;
    try put(allocator, &envelope, "schema_version", string(SCHEMA_VERSION));
    try put(allocator, &envelope, "kind", string("error"));
    try put(allocator, &envelope, "id", string(id));
    try put(allocator, &envelope, "payload", try api_error.toValue(allocator));
    try put(allocator, &envelope, "extensions", .{ .object = Object.empty });
    return .{ .object = envelope };
}

/// Require a JSON object at `path`.
pub fn requireObject(ctx: *Context, value: ?Value, path: []const u8) !Object {
    const actual = value orelse return ctx.fail("FIELD_REQUIRED", "缺少必填对象", path);
    return switch (actual) {
        .object => |object| object,
        else => ctx.fail("OBJECT_INVALID", "期望 JSON 对象", path),
    };
}

/// Read a required string field with a precise pointer path.
pub fn requireString(ctx: *Context, object: Object, key: []const u8, path: []const u8) ![]const u8 {
    const value = object.get(key) orelse return ctx.fail("FIELD_REQUIRED", "缺少必填字符串", path);
    return switch (value) {
        .string => |text| text,
        else => ctx.fail("STRING_INVALID", "期望 JSON 字符串", path),
    };
}

/// Read an optional string field, using `default_value` when absent or null.
pub fn optionalString(ctx: *Context, object: Object, key: []const u8, default_value: []const u8) !?[]const u8 {
    const value = object.get(key) orelse return default_value;
    return switch (value) {
        .null => null,
        .string => |text| text,
        else => ctx.fail("STRING_INVALID", "期望字符串或 null", key),
    };
}

/// Read a required array field.
pub fn requireArray(ctx: *Context, value: ?Value, path: []const u8) !Array {
    const actual = value orelse return ctx.fail("FIELD_REQUIRED", "缺少必填数组", path);
    return switch (actual) {
        .array => |array| array,
        else => ctx.fail("ARRAY_INVALID", "期望 JSON 数组", path),
    };
}

/// Parse a nonnegative integer from a JSON integer or decimal string exactly.
pub fn u64Value(ctx: *Context, value: Value, path: []const u8) !u64 {
    switch (value) {
        .integer => |number| {
            if (number < 0) return ctx.fail("NUMBER_OUT_OF_RANGE", "数值必须非负", path);
            return @intCast(number);
        },
        .number_string, .string => |text| {
            if (text.len == 0) return ctx.fail("NUMBER_INVALID", "空字符串不是十进制整数", path);
            for (text) |char| if (char < '0' or char > '9') {
                return ctx.fail("NUMBER_INVALID", "仅接受非负十进制整数字符串", path);
            };
            return std.fmt.parseInt(u64, text, 10) catch {
                return ctx.fail("NUMBER_OUT_OF_RANGE", "整数超出 uint64 或无法解析", path);
            };
        },
        .float => return ctx.fail("NUMBER_INVALID", "词频和整数参数不接受浮点数", path),
        else => return ctx.fail("NUMBER_INVALID", "期望整数或十进制字符串", path),
    }
}

/// Read an optional nonnegative integer with a default.
pub fn optionalU64(ctx: *Context, object: Object, key: []const u8, path: []const u8, default_value: u64) !u64 {
    const value = object.get(key) orelse return default_value;
    if (value == .null) return default_value;
    return u64Value(ctx, value, path);
}

/// Read an optional positive bounded integer as a `usize`.
pub fn optionalPositiveUsize(ctx: *Context, object: Object, key: []const u8, path: []const u8, default_value: usize) !usize {
    const number = try optionalU64(ctx, object, key, path, default_value);
    if (number == 0 or number > std.math.maxInt(usize)) {
        return ctx.fail("NUMBER_OUT_OF_RANGE", "上限必须是可表示的正整数", path);
    }
    return @intCast(number);
}

/// Read an optional boolean with a default.
pub fn optionalBool(ctx: *Context, object: Object, key: []const u8, default_value: bool) !bool {
    const value = object.get(key) orelse return default_value;
    return switch (value) {
        .bool => |flag| flag,
        else => ctx.fail("BOOLEAN_INVALID", "期望布尔值", key),
    };
}

/// Encode one JSON value to compact UTF-8 bytes using only the standard library.
pub fn stringifyAlloc(allocator: Allocator, value: Value) ![]u8 {
    var writer = std.Io.Writer.Allocating.init(allocator);
    errdefer writer.deinit();
    try std.json.Stringify.value(value, .{}, &writer.writer);
    var list = writer.toArrayList();
    return list.toOwnedSlice(allocator);
}

/// Parse one complete JSON document with duplicate-member rejection.
pub fn parse(allocator: Allocator, input: []const u8) !std.json.Parsed(Value) {
    return std.json.parseFromSlice(Value, allocator, input, .{
        .duplicate_field_behavior = .@"error",
        .parse_numbers = true,
    });
}

/// Append a warning object with a stable code, path and human-readable message.
pub fn addWarning(allocator: Allocator, warnings: *Array, code: []const u8, path: []const u8, message: []const u8) !void {
    var warning = Object.empty;
    try put(allocator, &warning, "code", string(code));
    try put(allocator, &warning, "path", string(path));
    try put(allocator, &warning, "message", string(message));
    try warnings.append(.{ .object = warning });
}

test "u64 strings and integers are exact" {
    var ctx = Context{ .allocator = std.testing.allocator };
    try std.testing.expectEqual(@as(u64, 120), try u64Value(&ctx, .{ .integer = 120 }, "/frequency"));
    try std.testing.expectEqual(@as(u64, 9007199254740993), try u64Value(&ctx, .{ .string = "9007199254740993" }, "/frequency"));
}
