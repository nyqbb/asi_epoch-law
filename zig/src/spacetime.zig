const std = @import("std");
const ju = @import("jsonutil.zig");

const Allocator = std.mem.Allocator;
const Value = ju.Value;

const six_names = [_][]const u8{
    "time_base",  "time_coefficient",  "time_range",
    "space_base", "space_coefficient", "space_range",
};

const six_chinese = [_][]const u8{
    "时间基数",
    "时间系数",
    "时间范围",
    "空间基数",
    "空间系数",
    "空间范围",
};

fn sideObject(ctx: *ju.Context, root: ju.Object, key: []const u8) !?ju.Object {
    const value = root.get(key) orelse return null;
    if (value == .null) return null;
    return try ju.requireObject(ctx, value, key);
}

fn dimensionOf(ctx: *ju.Context, object: ju.Object, path: []const u8) !?u64 {
    const dimension_value = object.get("dimension") orelse {
        if (object.get("维度")) |v| return try ju.u64Value(ctx, v, path);
        return null;
    };
    if (dimension_value == .null) return null;
    const dimension = try ju.u64Value(ctx, dimension_value, path);
    if (dimension == 0) return ctx.fail("DIMENSION_MISSING", "dimension 必须是正整数，不能由 shape 长度推断", path);
    return dimension;
}

fn typeName(object: ju.Object) ?[]const u8 {
    const value = object.get("value_type") orelse object.get("type") orelse return null;
    return switch (value) {
        .string => |text| text,
        else => null,
    };
}

/// Validate explicit shape rank and every extent using the same stable error
/// classes as Python: ARRAY_INVALID, SHAPE_INCOMPATIBLE, NUMBER_INVALID and
/// NUMBER_OUT_OF_RANGE.  Null/absent shape means undeclared, not rank zero.
fn validateShape(ctx: *ju.Context, allocator: Allocator, object: ju.Object, dimension: u64, path: []const u8) !?ju.Array {
    const shape_value = object.get("shape") orelse return null;
    if (shape_value == .null) return null;
    const shape_path = try std.fmt.allocPrint(allocator, "{s}/shape", .{path});
    const shape = try ju.requireArray(ctx, shape_value, shape_path);
    const rank = @as(u64, @intCast(shape.items.len));
    if (rank != dimension) {
        return ctx.fail("SHAPE_INCOMPATIBLE", "shape rank 必须等于显式 dimension", shape_path);
    }
    for (shape.items, 0..) |extent, index| {
        const extent_path = try std.fmt.allocPrint(allocator, "{s}/{d}", .{ shape_path, index });
        _ = try ju.u64Value(ctx, extent, extent_path);
    }
    return shape;
}

fn shapesCompatible(left: ?ju.Array, right: ?ju.Array) bool {
    if (left == null or right == null) return true;
    if (left.?.items.len != right.?.items.len) return false;
    for (left.?.items, right.?.items) |a, b| {
        if (a == .integer and b == .integer) {
            if (a.integer != b.integer) return false;
            continue;
        }
        if (a == .string and b == .string) {
            if (!std.mem.eql(u8, a.string, b.string)) return false;
            continue;
        }
        if (a == .number_string and b == .number_string) {
            if (!std.mem.eql(u8, a.number_string, b.number_string)) return false;
            continue;
        }
        return false;
    }
    return true;
}

fn mappingTarget(root: ju.Object) ?Value {
    return root.get("cross_dimension_mapping") orelse root.get("mapping");
}

/// Validate same-dimension/type/shape preconditions without applying an undefined formula.
pub fn guardCommand(ctx: *ju.Context, allocator: Allocator, payload: Value) !Value {
    const root = try ju.requireObject(ctx, payload, "/payload");
    const a = (try sideObject(ctx, root, "a")) orelse (try sideObject(ctx, root, "source")) orelse
        return ctx.fail("FIELD_REQUIRED", "缺少 A/source 时空对象", "/payload/a");
    const b = (try sideObject(ctx, root, "b")) orelse (try sideObject(ctx, root, "target")) orelse
        return ctx.fail("FIELD_REQUIRED", "缺少 B/target 时空对象", "/payload/b");

    var checks = ju.Array.init(allocator);
    var result_dimensions = ju.Object.empty;
    var mismatch_sides = ju.Array.init(allocator);
    var same = true;
    inline for (.{ .{ "time", "时间", "/payload/a/time", "/payload/b/time" }, .{ "space", "空间", "/payload/a/space", "/payload/b/space" } }) |side| {
        const a_time = if (a.get(side[0])) |v| v else a.get(side[1]) orelse Value.null;
        const b_time = if (b.get(side[0])) |v| v else b.get(side[1]) orelse Value.null;
        const a_object = if (a_time == .object) a_time.object else null;
        const b_object = if (b_time == .object) b_time.object else null;
        if (a_object == null or b_object == null) {
            return ctx.fail("DIMENSION_MISSING", "A/B 的时间与空间对象均必须显式提供 dimension", side[2]);
        }
        const a_dimension = try dimensionOf(ctx, a_object.?, side[2]);
        const b_dimension = try dimensionOf(ctx, b_object.?, side[3]);
        if (a_dimension == null or b_dimension == null) {
            return ctx.fail("DIMENSION_MISSING", "缺少显式 dimension；不得根据嵌套数组或 shape 猜测", side[2]);
        }
        const a_shape = try validateShape(ctx, allocator, a_object.?, a_dimension.?, side[2]);
        const b_shape = try validateShape(ctx, allocator, b_object.?, b_dimension.?, side[3]);
        if (a_dimension != b_dimension) {
            const mapping = mappingTarget(root);
            if (mapping == null or mapping.? == .null) {
                var details = ju.Object.empty;
                try ju.put(allocator, &details, "source_dimension", try ju.numberString(allocator, a_dimension.?));
                try ju.put(allocator, &details, "target_dimension", try ju.numberString(allocator, b_dimension.?));
                try ju.put(allocator, &details, "side", ju.string(side[0]));
                return ctx.failDetails("CROSS_DIMENSION_TARGET_REQUIRED", "跨维运算必须提供唯一目标映射，禁止隐式广播", side[2], .{ .object = details });
            }
            const mapping_object = try ju.requireObject(ctx, mapping, "/payload/cross_dimension_mapping");
            const target_path = mapping_object.get("target_path") orelse mapping_object.get("target") orelse
                return ctx.fail("TARGET_NOT_FOUND", "跨维映射缺少 target_path", "/payload/cross_dimension_mapping/target_path");
            if (target_path == .null) return ctx.fail("TARGET_AMBIGUOUS", "跨维目标不唯一，禁止猜测", "/payload/cross_dimension_mapping/target_path");
            if (mapping_object.get("allow_broadcast")) |broadcast| {
                if (broadcast == .bool and broadcast.bool) {
                    return ctx.fail("CROSS_DIMENSION_TARGET_REQUIRED", "默认不允许一对多广播；必须逐项指定目标", "/payload/cross_dimension_mapping/allow_broadcast");
                }
            }
            same = false;
            try mismatch_sides.append(ju.string(side[0]));
        }
        if (a_dimension == b_dimension and !shapesCompatible(a_shape, b_shape)) {
            return ctx.fail("SHAPE_INCOMPATIBLE", "同维数据的 shape 无法逐项对应", side[3]);
        }
        var check = ju.Object.empty;
        try ju.put(allocator, &check, "side", ju.string(side[0]));
        try ju.put(allocator, &check, "source_dimension", try ju.numberString(allocator, a_dimension.?));
        try ju.put(allocator, &check, "target_dimension", try ju.numberString(allocator, b_dimension.?));
        try ju.put(allocator, &check, "compatible", ju.boolean(a_dimension == b_dimension));
        if (a_dimension == b_dimension) {
            try ju.put(allocator, &check, "result_dimension", ju.string("same"));
        } else {
            try ju.put(allocator, &check, "result_dimension", try ju.numberString(allocator, b_dimension.?));
        }
        try ju.put(allocator, &result_dimensions, side[0], try ju.numberString(allocator, b_dimension.?));
        try checks.append(.{ .object = check });
    }

    const a_type = typeName(a) orelse typeName(if (a.get("space")) |v| if (v == .object) v.object else ju.Object.empty else ju.Object.empty);
    const b_type = typeName(b) orelse typeName(if (b.get("space")) |v| if (v == .object) v.object else ju.Object.empty else ju.Object.empty);
    if (a_type != null and b_type != null and !std.mem.eql(u8, a_type.?, b_type.?)) {
        return ctx.fail("VALUE_TYPE_MISMATCH", "A/B 值类型不一致；跨维也不能跳过类型检查", "/payload/a/value_type");
    }

    var result = ju.Object.empty;
    try ju.put(allocator, &result, "allowed", ju.boolean(true));
    try ju.put(allocator, &result, "same_dimensions", ju.boolean(same));
    try ju.put(allocator, &result, "result_dimension", ju.string(if (same) "same" else "target"));
    try ju.put(allocator, &result, "result_dimensions", .{ .object = result_dimensions });
    try ju.put(allocator, &result, "mismatch_sides", .{ .array = mismatch_sides });
    try ju.put(allocator, &result, "checks", .{ .array = checks });
    try ju.put(allocator, &result, "formula_status", ju.string("not_applied_00_06_required"));
    return .{ .object = result };
}

fn extractUnit(root: ju.Object) !?ju.Object {
    for ([_][]const u8{ "unit", "record", "elements" }) |key| {
        if (root.get(key)) |value| {
            if (value == .null) continue;
            return switch (value) {
                .object => |object| object,
                else => null,
            };
        }
    }
    return root;
}

/// Validate that a unit has only the six fixed operational elements and report missing slots.
pub fn sixValidateCommand(ctx: *ju.Context, allocator: Allocator, payload: Value) !Value {
    const root = try ju.requireObject(ctx, payload, "/payload");
    if (root.get("formula") != null and root.get("formula").? != .null) {
        try ctx.specRequired("00-06-six-variable-formulas", "/payload/formula");
    }
    if (root.get("calculate")) |calculate| {
        if (calculate != .bool or calculate.bool) try ctx.specRequired("00-06-six-variable-formulas", "/payload/calculate");
    }
    if (root.get("operation")) |operation| {
        const name = switch (operation) {
            .string => |text| text,
            else => null,
        };
        if (name == null or (!std.mem.eql(u8, name.?, "validate") and !std.mem.eql(u8, name.?, "check"))) {
            try ctx.specRequired("00-06-six-variable-formulas", "/payload/operation");
        }
    }

    var units = ju.Array.init(allocator);
    if (root.get("units")) |units_value| {
        const array = try ju.requireArray(ctx, units_value, "/payload/units");
        for (array.items) |item| {
            const object = try ju.requireObject(ctx, item, "/payload/units");
            try units.append(.{ .object = try validateUnit(ctx, allocator, object) });
        }
    } else {
        const unit = (try extractUnit(root)) orelse return ctx.fail("UNIT_INVALID", "unit 必须是对象", "/payload/unit");
        try units.append(.{ .object = try validateUnit(ctx, allocator, unit) });
    }
    const require_complete = if (root.get("require_complete")) |v| v == .bool and v.bool else false;
    if (require_complete) {
        for (units.items) |unit| {
            if (unit.object.get("missing_slots")) |missing| {
                if (missing.array.items.len > 0) return ctx.fail("SIX_ELEMENT_MISSING", "require_complete=true 时六个元素不得缺失", "/payload/unit");
            }
        }
    }
    var result = ju.Object.empty;
    try ju.put(allocator, &result, "valid", ju.boolean(true));
    try ju.put(allocator, &result, "element_count", ju.integer(6));
    try ju.put(allocator, &result, "fixed_elements", blk: {
        var array = ju.Array.init(allocator);
        for (six_names) |name| try array.append(ju.string(name));
        break :blk .{ .array = array };
    });
    try ju.put(allocator, &result, "units", .{ .array = units });
    try ju.put(allocator, &result, "formula_status", ju.string("SPEC_REQUIRED"));
    return .{ .object = result };
}

fn validateUnit(ctx: *ju.Context, allocator: Allocator, unit: ju.Object) !ju.Object {
    var missing = ju.Array.init(allocator);
    var present = ju.Array.init(allocator);
    for (six_names, six_chinese) |name, chinese| {
        const value = unit.get(name) orelse unit.get(chinese);
        if (value == null or value.? == .null) {
            try missing.append(ju.string(name));
        } else {
            try present.append(ju.string(name));
            if (value.? == .object) {
                const element = value.?.object;
                if (element.get("value")) |inner| {
                    if (inner == .null) try missing.append(ju.string(name));
                }
            }
        }
    }
    const allowed_metadata = [_][]const u8{
        "unit_ref", "id", "dimension", "shape", "coordinates", "coordinate", "attributes",
    };
    var it = unit.iterator();
    while (it.next()) |entry| {
        var known = false;
        for (six_names) |name| if (std.mem.eql(u8, entry.key_ptr.*, name)) {
            known = true;
        };
        for (six_chinese) |name| if (std.mem.eql(u8, entry.key_ptr.*, name)) {
            known = true;
        };
        for (allowed_metadata) |name| if (std.mem.eql(u8, entry.key_ptr.*, name)) {
            known = true;
        };
        if (!known and (std.mem.endsWith(u8, entry.key_ptr.*, "_base") or
            std.mem.endsWith(u8, entry.key_ptr.*, "_coefficient") or
            std.mem.endsWith(u8, entry.key_ptr.*, "_range")))
        {
            return ctx.fail("SIX_ELEMENT_COUNT_INVALID", "时空单元只能有时间/空间基数、系数、范围六个运算元素", entry.key_ptr.*);
        }
    }
    var result = ju.Object.empty;
    try ju.put(allocator, &result, "element_count", ju.integer(6));
    try ju.put(allocator, &result, "present", .{ .array = present });
    try ju.put(allocator, &result, "missing_slots", .{ .array = missing });
    try ju.put(allocator, &result, "status", ju.string(if (missing.items.len == 0) "complete" else "partial"));
    return result;
}

const Vector = struct { x: i64, y: i64, z: i64 };

fn directionVector(direction: []const u8) ?Vector {
    const mappings = [_]struct { name: []const u8, vector: Vector }{
        .{ .name = "上", .vector = .{ .x = 0, .y = 1, .z = 0 } },
        .{ .name = "+Y", .vector = .{ .x = 0, .y = 1, .z = 0 } },
        .{ .name = "下", .vector = .{ .x = 0, .y = -1, .z = 0 } },
        .{ .name = "-Y", .vector = .{ .x = 0, .y = -1, .z = 0 } },
        .{ .name = "左", .vector = .{ .x = -1, .y = 0, .z = 0 } },
        .{ .name = "-X", .vector = .{ .x = -1, .y = 0, .z = 0 } },
        .{ .name = "右", .vector = .{ .x = 1, .y = 0, .z = 0 } },
        .{ .name = "+X", .vector = .{ .x = 1, .y = 0, .z = 0 } },
        .{ .name = "前", .vector = .{ .x = 0, .y = 0, .z = 1 } },
        .{ .name = "+Z", .vector = .{ .x = 0, .y = 0, .z = 1 } },
        .{ .name = "后", .vector = .{ .x = 0, .y = 0, .z = -1 } },
        .{ .name = "-Z", .vector = .{ .x = 0, .y = 0, .z = -1 } },
    };
    for (mappings) |mapping| if (std.mem.eql(u8, direction, mapping.name)) return mapping.vector;
    return null;
}

/// Apply the confirmed axis aliases as a bounded displacement, not collision or penetration semantics.
pub fn directionTransformCommand(ctx: *ju.Context, allocator: Allocator, payload: Value) !Value {
    const root = try ju.requireObject(ctx, payload, "/payload");
    if (root.get("interpretation")) |interpretation| {
        const text = switch (interpretation) {
            .string => |text| text,
            else => return ctx.fail("DIRECTION_AMBIGUOUS", "interpretation 必须是字符串", "/payload/interpretation"),
        };
        if (!std.mem.eql(u8, text, "movement") and !std.mem.eql(u8, text, "displacement")) {
            try ctx.specRequired("00-06-direction-interpretation", "/payload/interpretation");
        }
    }
    const direction_text = try ju.requireString(ctx, root, "direction", "/payload/direction");
    const vector = directionVector(direction_text) orelse {
        if (std.mem.eql(u8, direction_text, "in") or std.mem.eql(u8, direction_text, "out") or
            std.mem.eql(u8, direction_text, "进来") or std.mem.eql(u8, direction_text, "出去"))
        {
            try ctx.specRequired("00-06-direction-interpretation", "/payload/direction");
        }
        return ctx.fail("DIRECTION_UNKNOWN", "未知方向；已确认映射仅为上/+Y、下/-Y、左/-X、右/+X、前/+Z、后/-Z", "/payload/direction");
    };
    const coordinates_value = root.get("coordinates") orelse root.get("position") orelse
        return ctx.fail("FIELD_REQUIRED", "缺少 coordinates/position", "/payload/coordinates");
    const coordinates = try ju.requireArray(ctx, coordinates_value, "/payload/coordinates");
    if (coordinates.items.len == 0 or coordinates.items.len > 3) {
        try ctx.specRequired("00-06-high-dimensional-coordinates", "/payload/coordinates");
    }
    const steps = try ju.optionalU64(ctx, root, "steps", "/payload/steps", 1);
    if (steps == 0 or steps > std.math.maxInt(i64)) return ctx.fail("NUMBER_OUT_OF_RANGE", "steps 必须是正的有界整数", "/payload/steps");
    var old = [3]i64{ 0, 0, 0 };
    for (coordinates.items, 0..) |coordinate, index| {
        old[index] = switch (coordinate) {
            .integer => |number| number,
            else => return ctx.fail("COORDINATE_INVALID", "坐标必须是整数；未定义精度和单位前不接受浮点", "/payload/coordinates"),
        };
    }
    const axis: usize = if (vector.x != 0) 0 else if (vector.y != 0) 1 else 2;
    if (axis >= coordinates.items.len) {
        return ctx.fail("DIMENSION_MISMATCH", "方向轴超出 coordinates 的维度；未定义隐式补零或升维", "/payload/coordinates");
    }
    const delta = @as(i64, @intCast(steps));
    const sign: i64 = if ((vector.x + vector.y + vector.z) > 0) 1 else -1;
    const movement = std.math.mul(i64, delta, sign) catch return ctx.fail("COORDINATE_OVERFLOW", "方向位移溢出", "/payload/steps");
    const new_axis = std.math.add(i64, old[axis], movement) catch return ctx.fail("COORDINATE_OVERFLOW", "新坐标溢出", "/payload/coordinates");
    var new = old;
    new[axis] = new_axis;

    var original_array = ju.Array.init(allocator);
    var new_array = ju.Array.init(allocator);
    for (old[0..coordinates.items.len]) |number| try original_array.append(ju.integer(number));
    for (new[0..coordinates.items.len]) |number| try new_array.append(ju.integer(number));
    var vector_array = ju.Array.init(allocator);
    try vector_array.append(ju.integer(vector.x));
    try vector_array.append(ju.integer(vector.y));
    try vector_array.append(ju.integer(vector.z));

    var result = ju.Object.empty;
    try ju.put(allocator, &result, "direction", ju.string(direction_text));
    try ju.put(allocator, &result, "interpretation", ju.string("displacement"));
    try ju.put(allocator, &result, "vector", .{ .array = vector_array });
    try ju.put(allocator, &result, "steps", ju.integer(steps));
    try ju.put(allocator, &result, "original_coordinates", .{ .array = original_array });
    try ju.put(allocator, &result, "new_coordinates", .{ .array = new_array });
    try ju.put(allocator, &result, "reversible", ju.boolean(true));
    try ju.put(allocator, &result, "collision_status", ju.string("not_checked"));
    return .{ .object = result };
}

test "direction aliases and coordinate bounds" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var ctx = ju.Context{ .allocator = allocator };
    try std.testing.expectEqual(@as(?Vector, Vector{ .x = 0, .y = 1, .z = 0 }), directionVector("上"));
    var payload = ju.Object.empty;
    try ju.put(allocator, &payload, "direction", ju.string("右"));
    var coords = ju.Array.init(allocator);
    try coords.append(ju.integer(2));
    try coords.append(ju.integer(3));
    try ju.put(allocator, &payload, "coordinates", .{ .array = coords });
    var result = try directionTransformCommand(&ctx, allocator, .{ .object = payload });
    const new_coords = result.object.get("new_coordinates").?.array;
    try std.testing.expectEqual(@as(i64, 3), new_coords.items[0].integer);
    try std.testing.expectEqual(@as(i64, 3), new_coords.items[1].integer);
}

test "six validation preserves missing slots" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const allocator = arena.allocator();
    var ctx = ju.Context{ .allocator = allocator };
    var unit = ju.Object.empty;
    try ju.put(allocator, &unit, "time_base", ju.integer(1));
    var result = try validateUnit(&ctx, allocator, unit);
    try std.testing.expectEqualStrings("partial", result.get("status").?.string);
    try std.testing.expectEqual(@as(usize, 5), result.get("missing_slots").?.array.items.len);
}
