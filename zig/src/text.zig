const std = @import("std");
const ju = @import("jsonutil.zig");

const Allocator = std.mem.Allocator;
const Value = ju.Value;

/// Validated Unicode text with code-point boundaries and UTF-8 byte offsets.
pub const TextIndex = struct {
    source: []const u8,
    /// Byte offset at each code-point boundary; length is `codepoint_count + 1`.
    byte_offsets: []usize,

    /// Decode and validate the complete input, recording every boundary.
    pub fn build(allocator: Allocator, source: []const u8) !TextIndex {
        var view = std.unicode.Utf8View.init(source) catch return error.InvalidUtf8;
        var iterator = view.iterator();
        var offsets = std.ArrayList(usize).empty;
        errdefer offsets.deinit(allocator);
        try offsets.append(allocator, 0);
        while (iterator.nextCodepointSlice()) |piece| {
            try offsets.append(allocator, offsets.items[offsets.items.len - 1] + piece.len);
        }
        return .{ .source = source, .byte_offsets = try offsets.toOwnedSlice(allocator) };
    }

    /// Release the boundary table; source bytes remain owned by the caller.
    pub fn deinit(self: *TextIndex, allocator: Allocator) void {
        allocator.free(self.byte_offsets);
    }

    /// Number of Unicode code points (not grapheme clusters or UTF-16 units).
    pub fn length(self: TextIndex) usize {
        return self.byte_offsets.len - 1;
    }

    /// Return the exact source bytes for a half-open code-point span.
    pub fn slice(self: TextIndex, start: usize, end: usize) []const u8 {
        return self.source[self.byte_offsets[start]..self.byte_offsets[end]];
    }

    /// Convert one code-point boundary to its UTF-8 byte offset.
    pub fn utf8At(self: TextIndex, index: usize) usize {
        return self.byte_offsets[index];
    }

    /// Validate `0 <= start <= end <= length` and return the normalized span.
    pub fn ensureSpan(ctx: *ju.Context, self: TextIndex, start_value: Value, end_value: Value, path: []const u8) ![2]usize {
        const text_length = self.length();
        const start_u64 = try ju.u64Value(ctx, start_value, path);
        const end_u64 = try ju.u64Value(ctx, end_value, path);
        if (start_u64 > text_length or end_u64 > text_length or start_u64 > end_u64) {
            return ctx.fail("SPAN_INVALID", "区间必须满足 0 <= start <= end <= text_length", path);
        }
        return .{ @intCast(start_u64), @intCast(end_u64) };
    }
};

/// Convert a UTF-8 dictionary key to a validated code-point length.
pub fn keyLength(allocator: Allocator, key: []const u8) !?usize {
    var index = TextIndex.build(allocator, key) catch return null;
    defer index.deinit(allocator);
    return index.length();
}

/// Build the deterministic `text.offsets` result, optionally for one span.
pub fn offsetsCommand(ctx: *ju.Context, allocator: Allocator, payload: Value) !Value {
    const object = try ju.requireObject(ctx, payload, "/payload");
    const text = try ju.requireString(ctx, object, "text", "/payload/text");
    if (object.get("normalize") != null and object.get("normalize").? != .null) {
        const normalize = try ju.requireString(ctx, object, "normalize", "/payload/normalize");
        if (!std.mem.eql(u8, normalize, "none")) {
            try ctx.specRequired("SEG-D13", "/payload/normalize");
        }
    }
    var index = TextIndex.build(allocator, text) catch {
        return ctx.fail("TEXT_INVALID_UTF8", "输入不是合法 UTF-8", "/payload/text");
    };
    defer index.deinit(allocator);

    var start: usize = 0;
    var end: usize = index.length();
    const start_present = object.get("start") != null and object.get("start").? != .null;
    const end_present = object.get("end") != null and object.get("end").? != .null;
    if (start_present or end_present or object.get("span") != null) {
        var start_value = object.get("start") orelse Value{ .integer = 0 };
        var end_value = object.get("end") orelse Value{ .integer = @intCast(index.length()) };
        if (object.get("span")) |span_value| {
            const span_object = try ju.requireObject(ctx, span_value, "/payload/span");
            if (span_object.get("start")) |value| start_value = value;
            if (span_object.get("end")) |value| end_value = value;
        }
        const span = try TextIndex.ensureSpan(ctx, index, start_value, end_value, "/payload/span");
        start = span[0];
        end = span[1];
    }

    var byte_offsets = ju.Array.init(allocator);
    for (index.byte_offsets) |offset| try byte_offsets.append(ju.integer(offset));

    var codepoints = ju.Array.init(allocator);
    for (0..index.length()) |i| {
        var item = ju.Object.empty;
        try ju.put(allocator, &item, "index", ju.integer(i));
        try ju.put(allocator, &item, "start", ju.integer(i));
        try ju.put(allocator, &item, "end", ju.integer(i + 1));
        try ju.put(allocator, &item, "length", ju.integer(1));
        try ju.put(allocator, &item, "utf8_start", ju.integer(index.utf8At(i)));
        try ju.put(allocator, &item, "utf8_end", ju.integer(index.utf8At(i + 1)));
        try ju.put(allocator, &item, "text", ju.string(index.slice(i, i + 1)));
        try codepoints.append(.{ .object = item });
    }

    var span_object = ju.Object.empty;
    try ju.put(allocator, &span_object, "start", ju.integer(start));
    try ju.put(allocator, &span_object, "end", ju.integer(end));
    try ju.put(allocator, &span_object, "length", ju.integer(end - start));
    try ju.put(allocator, &span_object, "utf8_start", ju.integer(index.utf8At(start)));
    try ju.put(allocator, &span_object, "utf8_end", ju.integer(index.utf8At(end)));
    try ju.put(allocator, &span_object, "text", ju.string(index.slice(start, end)));

    var result = ju.Object.empty;
    try ju.put(allocator, &result, "text", ju.string(text));
    try ju.put(allocator, &result, "text_length", ju.integer(index.length()));
    try ju.put(allocator, &result, "length", ju.integer(index.length()));
    try ju.put(allocator, &result, "utf8_length", ju.integer(text.len));
    try ju.put(allocator, &result, "utf8_offsets", .{ .array = byte_offsets });
    try ju.put(allocator, &result, "codepoints", .{ .array = codepoints });
    try ju.put(allocator, &result, "span", .{ .object = span_object });
    return .{ .object = result };
}

test "Unicode code-point and UTF-8 offsets cover emoji and combining marks" {
    const allocator = std.testing.allocator;
    const text = "A\n汉😀e\u{301}";
    var index = try TextIndex.build(allocator, text);
    defer index.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 6), index.length());
    try std.testing.expectEqual(@as(usize, 1), index.utf8At(1));
    try std.testing.expectEqual(@as(usize, 2), index.utf8At(2));
    try std.testing.expectEqual(@as(usize, 5), index.utf8At(3));
    try std.testing.expectEqualStrings("😀", index.slice(3, 4));
    try std.testing.expectEqualStrings("e\u{301}", index.slice(4, 6));
}

test "text.offsets rejects reversed spans" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var ctx = ju.Context{ .allocator = allocator };
    var payload = ju.Object.empty;
    try ju.put(allocator, &payload, "text", ju.string("苹果"));
    try ju.put(allocator, &payload, "start", ju.integer(2));
    try ju.put(allocator, &payload, "end", ju.integer(1));
    try std.testing.expectError(error.Api, offsetsCommand(&ctx, allocator, .{ .object = payload }));
    try std.testing.expectEqualStrings("SPAN_INVALID", ctx.api_error.?.code);
}
