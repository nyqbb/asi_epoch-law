const std = @import("std");
const ju = @import("jsonutil.zig");
const text_mod = @import("text.zig");

const Allocator = std.mem.Allocator;
const Value = ju.Value;
const TextIndex = text_mod.TextIndex;

const default_symbols = [_][]const u8{
    "。",
    "，",
    "、",
    "；",
    "：",
    "？",
    "！",
    ".",
    ",",
    ";",
    ":",
    "?",
    "!",
    "/",
    "＼",
    "\\",
    "｜",
    "|",
    "（",
    "）",
    "【",
    "】",
    "〔",
    "〕",
    "［",
    "］",
    "｛",
    "｝",
    "《",
    "》",
    "〈",
    "〉",
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    "<",
    ">",
    "“",
    "”",
    "‘",
    "’",
    "「",
    "」",
    "『",
    "』",
    "\"",
    "'",
    "«",
    "»",
    "‹",
    "›",
    "…",
    "—",
    "–",
    "～",
    "~",
    "·",
    "・",
    "•",
    "※",
    "§",
    "¶",
    "†",
    "‡",
};

const allowed_condition_ops = [_][]const u8{
    "char_in", "text_in", "at_start", "at_end", "match_range",
};

const allowed_action_ops = [_][]const u8{
    "add_candidate", "cut", "boundary", "mark", "stop", "stop_on_match",
};

const Condition = struct {
    op: []const u8,
    object: ju.Object,
    path: []const u8,
};

const Action = struct {
    op: []const u8,
    object: ju.Object,
    path: []const u8,
};

const Rule = struct {
    id: []const u8,
    path: []const u8,
    layer: u64,
    priority: u64,
    index: usize,
    enabled: bool,
    stop_on_match: bool,
    pos: ?[]const u8,
    word_type: ?[]const u8,
    length: ?usize,
    conditions: []const Condition,
    actions: []const Action,
};

const RuleHit = struct {
    rule: Rule,
    start: usize,
    end: usize,
    stopped: bool,
    action_count: usize,
    candidate_count: usize,
};

const Candidate = struct {
    text: []const u8,
    start: usize,
    end: usize,
    length: usize,
    frequency: ?u64,
    rank_frequency: u64,
    missing_frequency: bool,
    pos: ?[]const u8,
    language: ?[]const u8,
    word_type: ?[]const u8,
    corpus_id: ?[]const u8,
    priority: u64,
    entry_index: usize,
    origin: []const u8,
    rule_ref: ?[]const u8 = null,
    dictionary_ref: ?[]const u8 = null,
    cut: bool = false,
    whitespace: bool = false,
    control: bool = false,
    mark: ?Value = null,
    category: []const u8 = "text",
};

const Decision = struct {
    start: usize,
    end: usize,
    candidate: ?Candidate,
    symbol: bool,
    unknown: bool,
    origin: []const u8,
    cut: bool = false,
    whitespace: bool = false,
    control: bool = false,
    rule_ref: ?[]const u8 = null,
    mark: ?Value = null,
    category: []const u8 = "text",
};

const Frame = struct {
    position: usize,
    candidates: std.ArrayList(Candidate),
    next: usize = 0,
};

const NewWord = struct {
    text: []const u8,
    count: u64 = 1,
    first: usize,
    last: usize,
    token_indexes: std.ArrayList(usize),

    fn lessThan(_: void, left: NewWord, right: NewWord) bool {
        return std.mem.order(u8, left.text, right.text) == .lt;
    }
};

const Limits = struct {
    max_text_chars: usize = 1_000_000,
    max_steps: usize = 10_000_000,
    max_backtracks: usize = 10_000,
    max_candidates_per_position: usize = 128,
    max_new_word_candidates: usize = 10_000,
    max_rules: usize = 10_000,
    max_rule_matches: usize = 1_000_000,
};

const Options = struct {
    mode: []const u8 = "degraded",
    unknown_mode: []const u8 = "char",
    path_failure_policy: []const u8 = "unknown_fallback",
    ambiguity_mode: []const u8 = "frequency_after_longest",
    cross_bucket_policy: []const u8 = "degrade_stable",
    trace: bool = false,
    new_words: bool = true,
    statistics: bool = true,
    hierarchy: bool = false,
    pos: bool = true,
    limits: Limits = .{},
};

const SortContext = struct {
    compare_frequency: bool,

    /// Deterministic candidate ordering: frequency, priority, length, text, input order.
    pub fn lessThan(self: SortContext, left: Candidate, right: Candidate) bool {
        if (self.compare_frequency and left.rank_frequency != right.rank_frequency) {
            return left.rank_frequency > right.rank_frequency;
        }
        if (left.priority != right.priority) return left.priority > right.priority;
        if (left.length != right.length) return left.length > right.length;
        const order = std.mem.order(u8, left.text, right.text);
        if (order != .eq) return order == .lt;
        if (left.rule_ref != null and right.rule_ref != null) {
            const rule_order = std.mem.order(u8, left.rule_ref.?, right.rule_ref.?);
            if (rule_order != .eq) return rule_order == .lt;
        } else if (left.rule_ref != null) {
            return true;
        } else if (right.rule_ref != null) {
            return false;
        }
        return left.entry_index < right.entry_index;
    }
};

const Bucket = struct {
    language: []const u8,
    word_type: []const u8,
    corpus_id: []const u8,
};

fn registeredOp(op: []const u8, allowed: []const []const u8) bool {
    for (allowed) |candidate| if (std.mem.eql(u8, op, candidate)) return true;
    return false;
}

fn freeRules(allocator: Allocator, rules: []Rule) void {
    for (rules) |rule| {
        if (rule.conditions.len > 0) allocator.free(rule.conditions);
        if (rule.actions.len > 0) allocator.free(rule.actions);
    }
    if (rules.len > 0) allocator.free(rules);
}

/// Parse and validate only the confirmed first-three-layer declarative rules.
/// Unknown condition/action operators are rejected before scanning.
fn parseRules(ctx: *ju.Context, allocator: Allocator, rules_value: ?Value) ![]Rule {
    const raw = rules_value orelse return &.{};
    var document = raw;
    if (document == .object and document.object.get("payload") != null) {
        document = document.object.get("payload").?;
    }
    const object = try ju.requireObject(ctx, document, "/payload/rules");
    const layers_value = object.get("layers") orelse return &.{};
    const layers = try ju.requireArray(ctx, layers_value, "/payload/rules/layers");
    var rules = std.ArrayList(Rule).empty;
    errdefer {
        for (rules.items) |rule| {
            if (rule.conditions.len > 0) allocator.free(rule.conditions);
            if (rule.actions.len > 0) allocator.free(rule.actions);
        }
        rules.deinit(allocator);
    }
    for (layers.items, 0..) |layer_value, layer_index| {
        const path = try std.fmt.allocPrint(allocator, "/payload/rules/layers/{d}", .{layer_index});
        const layer = try ju.requireObject(ctx, layer_value, path);
        const layer_path = try std.fmt.allocPrint(allocator, "{s}/layer", .{path});
        const number = try ju.optionalU64(ctx, layer, "layer", layer_path, 0);
        if (number > 3) try ctx.specRequired("SEG-D02", layer_path);
        if (number < 1) return ctx.fail("RULE_SET_INVALID", "layer 必须是 1～3 的正整数", layer_path);
        const layer_enabled = try ju.optionalBool(ctx, layer, "enabled", true);
        const layer_priority = try ju.optionalU64(ctx, layer, "priority", try std.fmt.allocPrint(allocator, "{s}/priority", .{path}), 0);
        if (layer.get("rules")) |rule_values| {
            const rules_path = try std.fmt.allocPrint(allocator, "{s}/rules", .{path});
            const rule_array = try ju.requireArray(ctx, rule_values, rules_path);
            for (rule_array.items, 0..) |rule_value, rule_index| {
                const rule_path = try std.fmt.allocPrint(allocator, "{s}/rules/{d}", .{ path, rule_index });
                const rule_object = try ju.requireObject(ctx, rule_value, rule_path);
                const id = if (rule_object.get("rule_id") orelse rule_object.get("id")) |id_value| switch (id_value) {
                    .string => |text| blk: {
                        if (text.len == 0) return ctx.fail("RULE_SET_INVALID", "rule_id 不得为空", try std.fmt.allocPrint(allocator, "{s}/rule_id", .{rule_path}));
                        break :blk text;
                    },
                    else => return ctx.fail("RULE_SET_INVALID", "rule_id 必须是字符串", try std.fmt.allocPrint(allocator, "{s}/rule_id", .{rule_path})),
                } else try std.fmt.allocPrint(allocator, "layer-{d}.rule-{d}", .{ number, rule_index });
                const rule_priority = try ju.optionalU64(ctx, rule_object, "priority", try std.fmt.allocPrint(allocator, "{s}/priority", .{rule_path}), layer_priority);
                const enabled = layer_enabled and try ju.optionalBool(ctx, rule_object, "enabled", true);
                const stop_on_match = try ju.optionalBool(ctx, rule_object, "stop_on_match", false);
                const declared_length = try ju.optionalU64(ctx, rule_object, "length", try std.fmt.allocPrint(allocator, "{s}/length", .{rule_path}), 0);
                if (declared_length > std.math.maxInt(usize)) return ctx.fail("RULE_SET_INVALID", "规则长度超出宿主范围", rule_path);

                var conditions = std.ArrayList(Condition).empty;
                errdefer conditions.deinit(allocator);
                if (rule_object.get("conditions")) |conditions_value| {
                    const conditions_path = try std.fmt.allocPrint(allocator, "{s}/conditions", .{rule_path});
                    const condition_array = try ju.requireArray(ctx, conditions_value, conditions_path);
                    for (condition_array.items, 0..) |condition_value, condition_index| {
                        const condition_path = try std.fmt.allocPrint(allocator, "{s}/{d}", .{ conditions_path, condition_index });
                        const condition_object = try ju.requireObject(ctx, condition_value, condition_path);
                        const op_value = (condition_object.get("op") orelse condition_object.get("operator")) orelse
                            return ctx.fail("RULE_SET_INVALID", "条件缺少 op/operator", condition_path);
                        const op = switch (op_value) {
                            .string => |text| text,
                            else => return ctx.fail("RULE_SET_INVALID", "条件操作符必须是字符串", condition_path),
                        };
                        if (!registeredOp(op, &allowed_condition_ops)) {
                            const op_path = try std.fmt.allocPrint(allocator, "{s}/op", .{condition_path});
                            return ctx.fail("RULE_SET_INVALID", "未知或未注册的条件操作符", op_path);
                        }
                        try validateConditionShape(ctx, allocator, condition_object, op, condition_path);
                        try conditions.append(allocator, .{ .op = op, .object = condition_object, .path = condition_path });
                    }
                }

                var actions = std.ArrayList(Action).empty;
                errdefer actions.deinit(allocator);
                var actions_value = rule_object.get("actions") orelse rule_object.get("action");
                if (actions_value == null) {
                    if (rule_object.get("candidate")) |candidate_value| {
                        if (candidate_value != .object) return ctx.fail("RULE_SET_INVALID", "candidate 简写必须是动作对象", rule_path);
                        var candidate_action = candidate_value.object;
                        try ju.put(allocator, &candidate_action, "op", ju.string("add_candidate"));
                        actions_value = .{ .object = candidate_action };
                    }
                }
                if (actions_value) |action_values| {
                    const actions_path = try std.fmt.allocPrint(allocator, "{s}/actions", .{rule_path});
                    if (action_values == .array) {
                        for (action_values.array.items, 0..) |action_value, action_index| {
                            try parseAction(ctx, allocator, action_value, actions_path, action_index, &actions);
                        }
                    } else {
                        try parseAction(ctx, allocator, action_values, actions_path, 0, &actions);
                    }
                }
                try rules.append(allocator, .{
                    .id = id,
                    .path = rule_path,
                    .layer = number,
                    .priority = rule_priority,
                    .index = rule_index,
                    .enabled = enabled,
                    .stop_on_match = stop_on_match,
                    .pos = optionalText(rule_object, "pos"),
                    .word_type = optionalText(rule_object, "word_type"),
                    .length = if (declared_length > 0) @as(?usize, @intCast(declared_length)) else null,
                    .conditions = try conditions.toOwnedSlice(allocator),
                    .actions = try actions.toOwnedSlice(allocator),
                });
            }
        }
    }
    std.mem.sort(Rule, rules.items, {}, RuleSortContext.lessThan);
    return rules.toOwnedSlice(allocator);
}

const RuleSortContext = struct {
    fn lessThan(_: void, left: Rule, right: Rule) bool {
        if (left.layer != right.layer) return left.layer < right.layer;
        if (left.priority != right.priority) return left.priority > right.priority;
        const order = std.mem.order(u8, left.id, right.id);
        if (order != .eq) return order == .lt;
        return left.index < right.index;
    }
};

fn validateConditionShape(ctx: *ju.Context, allocator: Allocator, object: ju.Object, op: []const u8, path: []const u8) !void {
    if (std.mem.eql(u8, op, "at_start") or std.mem.eql(u8, op, "at_end")) {
        if (object.get("value")) |value| if (value != .bool and value != .null) {
            return ctx.fail("RULE_SET_INVALID", "at_start/at_end 的 value 必须是布尔值", path);
        };
        if (object.get("length")) |value| {
            const length = try ju.u64Value(ctx, value, try std.fmt.allocPrint(allocator, "{s}/length", .{path}));
            if (length == 0) return ctx.fail("RULE_SET_INVALID", "at_end length 必须为正整数", path);
        }
        return;
    }
    if (std.mem.eql(u8, op, "match_range")) {
        inline for (.{ "start", "end", "min", "max" }) |key| {
            if (object.get(key)) |value| _ = try ju.u64Value(ctx, value, try std.fmt.allocPrint(allocator, "{s}/{s}", .{ path, key }));
        }
        if (object.get("value") orelse object.get("range") orelse object.get("span")) |value| {
            if (value != .array or value.array.items.len != 2) {
                return ctx.fail("RULE_SET_INVALID", "match_range 需要两个非负整数组成的范围", path);
            }
            for (value.array.items) |item| _ = try ju.u64Value(ctx, item, path);
        } else if ((object.get("start") orelse object.get("min")) == null or
            (object.get("end") orelse object.get("max")) == null)
        {
            return ctx.fail("RULE_SET_INVALID", "match_range 需要 start/end、min/max 或 range", path);
        }
        return;
    }
    const operand = object.get("value") orelse object.get("values") orelse
        object.get("chars") orelse object.get("texts") orelse object.get("text") orelse
        return ctx.fail("RULE_SET_INVALID", "char_in/text_in 需要非空字面量值", path);
    switch (operand) {
        .string => |text| if (text.len == 0) {
            return ctx.fail("RULE_SET_INVALID", "条件字符串不得为空", path);
        },
        .array => |array| {
            if (array.items.len == 0) return ctx.fail("RULE_SET_INVALID", "条件值数组不得为空", path);
            for (array.items) |item| {
                if (item != .string or item.string.len == 0) {
                    return ctx.fail("RULE_SET_INVALID", "条件候选值必须是非空字符串", path);
                }
            }
        },
        else => return ctx.fail("RULE_SET_INVALID", "条件 value/values 必须是字符串或字符串数组", path),
    }
}

fn parseAction(ctx: *ju.Context, allocator: Allocator, value: Value, actions_path: []const u8, index: usize, actions: *std.ArrayList(Action)) !void {
    const path = try std.fmt.allocPrint(allocator, "{s}/{d}", .{ actions_path, index });
    const object = if (value == .object) value.object else ju.Object.empty;
    const op = if (value == .string) value.string else blk: {
        const op_value = object.get("op") orelse object.get("operator") orelse object.get("type") orelse
            return ctx.fail("RULE_SET_INVALID", "动作缺少 op/operator/type", path);
        break :blk switch (op_value) {
            .string => |text| text,
            else => return ctx.fail("RULE_SET_INVALID", "动作操作符必须是字符串", path),
        };
    };
    if (!registeredOp(op, &allowed_action_ops)) {
        return ctx.fail("RULE_SET_INVALID", "未知或未注册的动作操作符", try std.fmt.allocPrint(allocator, "{s}/op", .{path}));
    }
    if (object.get("length")) |length_value| {
        const length = try ju.u64Value(ctx, length_value, try std.fmt.allocPrint(allocator, "{s}/length", .{path}));
        if (length == 0 or length > std.math.maxInt(usize)) return ctx.fail("RULE_SET_INVALID", "emit_candidate 长度必须为正整数", path);
    }
    if (std.mem.eql(u8, op, "mark")) {
        const mark_value = object.get("mark") orelse object.get("value") orelse object.get("name") orelse
            return ctx.fail("RULE_SET_INVALID", "mark 动作需要非空字符串 mark/value/name", path);
        if (mark_value != .string or mark_value.string.len == 0) {
            return ctx.fail("RULE_SET_INVALID", "mark 动作需要非空字符串 mark/value/name", path);
        }
    }
    if (std.mem.eql(u8, op, "add_candidate")) {
        if (object.get("length") == null and object.get("text") == null) {
            return ctx.fail("RULE_SET_INVALID", "add_candidate 需要正整数 length 或匹配的 text", path);
        }
        if (object.get("text")) |text| if (text != .string or text.string.len == 0) {
            return ctx.fail("RULE_SET_INVALID", "add_candidate text 必须是非空字符串", path);
        };
    }
    if (std.mem.eql(u8, op, "boundary")) {
        if (object.get("length")) |length_value| {
            const length = try ju.u64Value(ctx, length_value, try std.fmt.allocPrint(allocator, "{s}/length", .{path}));
            if (length == 0 or length > std.math.maxInt(usize)) return ctx.fail("RULE_SET_INVALID", "boundary 长度必须为正整数", path);
        }
    }
    try actions.append(allocator, .{ .op = op, .object = object, .path = path });
}

/// Public validation entry point used by tests and envelope validation.
pub fn validateRules(ctx: *ju.Context, allocator: Allocator, rules_value: Value) !void {
    const rules = try parseRules(ctx, allocator, rules_value);
    freeRules(allocator, rules);
}

fn parseOptions(ctx: *ju.Context, allocator: Allocator, payload: ju.Object) !Options {
    var options = Options{};
    options.mode = try ju.optionalString(ctx, payload, "mode", "degraded") orelse "degraded";
    if (!std.mem.eql(u8, options.mode, "strict") and !std.mem.eql(u8, options.mode, "degraded")) {
        return ctx.fail("MODE_INVALID", "mode 只支持 strict 或 degraded", "/payload/mode");
    }
    if (payload.get("profile")) |profile_value| {
        if (profile_value != .null) {
            const profile = try ju.requireObject(ctx, profile_value, "/payload/profile");
            options.unknown_mode = try ju.optionalString(ctx, profile, "unknown_mode", "char") orelse "char";
            options.path_failure_policy = try ju.optionalString(ctx, profile, "path_failure_policy", "unknown_fallback") orelse "unknown_fallback";
            options.ambiguity_mode = try ju.optionalString(ctx, profile, "ambiguity_mode", "frequency_after_longest") orelse "frequency_after_longest";
            options.cross_bucket_policy = try ju.optionalString(ctx, profile, "cross_bucket_policy", "degrade_stable") orelse "degrade_stable";
            options.limits.max_text_chars = try ju.optionalPositiveUsize(ctx, profile, "max_text_chars", "/payload/profile/max_text_chars", options.limits.max_text_chars);
            options.limits.max_steps = try ju.optionalPositiveUsize(ctx, profile, "max_steps", "/payload/profile/max_steps", options.limits.max_steps);
            options.limits.max_backtracks = try ju.optionalPositiveUsize(ctx, profile, "max_backtracks", "/payload/profile/max_backtracks", options.limits.max_backtracks);
            options.limits.max_candidates_per_position = try ju.optionalPositiveUsize(ctx, profile, "max_candidates_per_position", "/payload/profile/max_candidates_per_position", options.limits.max_candidates_per_position);
            options.limits.max_new_word_candidates = try ju.optionalPositiveUsize(ctx, profile, "max_new_word_candidates", "/payload/profile/max_new_word_candidates", options.limits.max_new_word_candidates);
            options.limits.max_rules = try ju.optionalPositiveUsize(ctx, profile, "max_rules", "/payload/profile/max_rules", options.limits.max_rules);
            options.limits.max_rule_matches = try ju.optionalPositiveUsize(ctx, profile, "max_rule_matches", "/payload/profile/max_rule_matches", options.limits.max_rule_matches);
        }
    }
    if (!std.mem.eql(u8, options.unknown_mode, "char") and !std.mem.eql(u8, options.unknown_mode, "run")) {
        return ctx.fail("UNKNOWN_MODE_INVALID", "unknown_mode 只支持 char 或 run", "/payload/profile/unknown_mode");
    }
    if (!std.mem.eql(u8, options.path_failure_policy, "unknown_fallback") and !std.mem.eql(u8, options.path_failure_policy, "strict")) {
        return ctx.fail("PATH_POLICY_INVALID", "path_failure_policy 只支持 unknown_fallback 或 strict", "/payload/profile/path_failure_policy");
    }
    if (std.mem.eql(u8, options.ambiguity_mode, "path_score")) {
        try ctx.specRequired("SEG-D08", "/payload/profile/ambiguity_mode");
    }
    if (!std.mem.eql(u8, options.ambiguity_mode, "frequency_after_longest")) {
        return ctx.fail("AMBIGUITY_MODE_INVALID", "未知 ambiguity_mode", "/payload/profile/ambiguity_mode");
    }
    if (!std.mem.eql(u8, options.cross_bucket_policy, "degrade_stable") and
        !std.mem.eql(u8, options.cross_bucket_policy, "error"))
    {
        return ctx.fail("FREQUENCY_POLICY_INVALID", "cross_bucket_policy 只支持 degrade_stable 或 error", "/payload/profile/cross_bucket_policy");
    }

    if (payload.get("return_options")) |return_value| {
        if (return_value != .null) {
            const returns = try ju.requireObject(ctx, return_value, "/payload/return_options");
            options.trace = try ju.optionalBool(ctx, returns, "trace", false);
            options.new_words = try ju.optionalBool(ctx, returns, "new_words", true);
            options.statistics = try ju.optionalBool(ctx, returns, "statistics", true);
            options.hierarchy = try ju.optionalBool(ctx, returns, "hierarchy", false);
            options.pos = try ju.optionalBool(ctx, returns, "pos", true);
        }
    }

    if (payload.get("frequency_policy")) |policy_value| {
        if (policy_value != .null) {
            const policy = try ju.requireObject(ctx, policy_value, "/payload/frequency_policy");
            const mode = try ju.optionalString(ctx, policy, "mode", "raw_within_bucket") orelse "raw_within_bucket";
            if (std.mem.eql(u8, mode, "normalized_score") or std.mem.eql(u8, mode, "integer_multiplier")) {
                try ctx.specRequired("SEG-D17", "/payload/frequency_policy/mode");
            }
            if (!std.mem.eql(u8, mode, "raw_within_bucket")) {
                return ctx.fail("FREQUENCY_POLICY_INVALID", "未知 frequency policy mode", "/payload/frequency_policy/mode");
            }
            if (policy.get("on_overflow")) |on_overflow| {
                const text = switch (on_overflow) {
                    .string => |text| text,
                    else => return ctx.fail("POLICY_INVALID", "on_overflow 必须是字符串", "/payload/frequency_policy/on_overflow"),
                };
                if (!std.mem.eql(u8, text, "error") and !std.mem.eql(u8, text, "saturate")) {
                    return ctx.fail("POLICY_INVALID", "on_overflow 只支持 error 或 saturate", "/payload/frequency_policy/on_overflow");
                }
            }
        }
    }
    _ = allocator;
    return options;
}

fn entryPayload(value: Value) ju.Object {
    if (value == .object) {
        if (value.object.get("payload")) |payload| {
            if (payload == .object) return payload.object;
        }
        return value.object;
    }
    return ju.Object.empty;
}

fn optionalText(object: ju.Object, key: []const u8) ?[]const u8 {
    const value = object.get(key) orelse return null;
    return switch (value) {
        .string => |text| text,
        else => null,
    };
}

fn parseDictionary(
    ctx: *ju.Context,
    allocator: Allocator,
    payload: ju.Object,
    entries: *std.ArrayList(Candidate),
    warnings: *ju.Array,
) !void {
    const dictionary_value = payload.get("dictionary") orelse payload.get("entries") orelse return;
    const dictionary = switch (dictionary_value) {
        .array => |array| array,
        .object => |object| blk: {
            if (object.get("entries")) |nested| {
                if (nested == .array) break :blk nested.array;
            }
            return ctx.fail("DICTIONARY_INVALID", "dictionary 必须是词条数组或含 entries 的对象", "/payload/dictionary");
        },
        else => return ctx.fail("DICTIONARY_INVALID", "dictionary 必须是数组", "/payload/dictionary"),
    };

    var warned_missing = std.StringHashMap(void).init(allocator);
    defer warned_missing.deinit();
    var warned_metadata = std.StringHashMap(void).init(allocator);
    defer warned_metadata.deinit();

    for (dictionary.items, 0..) |entry_value, index| {
        const object = entryPayload(entry_value);
        const key = optionalText(object, "key") orelse optionalText(object, "display_text") orelse {
            return ctx.fail("DICTIONARY_ENTRY_INVALID", "词条缺少 key", "/payload/dictionary");
        };
        if (key.len == 0) return ctx.fail("DICTIONARY_ENTRY_INVALID", "词条 key 不能为空", "/payload/dictionary");
        if (object.get("flags")) |flags_value| {
            if (flags_value == .object) {
                if (flags_value.object.get("enabled")) |enabled| {
                    if (enabled == .bool and !enabled.bool) continue;
                }
            }
        }
        const length = (text_mod.keyLength(allocator, key) catch null) orelse {
            return ctx.fail("DICTIONARY_ENTRY_INVALID", "词条 key 不是合法 UTF-8", "/payload/dictionary");
        };
        var frequency: ?u64 = null;
        var missing_frequency = false;
        if (object.get("frequency")) |frequency_value| {
            if (frequency_value != .null) {
                frequency = try ju.u64Value(ctx, frequency_value, "/payload/dictionary/frequency");
            } else missing_frequency = true;
        } else missing_frequency = true;
        const language = optionalText(object, "language");
        const word_type = optionalText(object, "word_type");
        const corpus_id = optionalText(object, "corpus_id");
        if (language == null or word_type == null or corpus_id == null) {
            if (!warned_metadata.contains(key)) {
                try warned_metadata.put(key, {});
                try ju.addWarning(allocator, warnings, "FREQUENCY_METADATA_MISSING", "/payload/dictionary", "语言、词类型或语料缺失，已归入 unknown 桶");
            }
        }
        if (missing_frequency and !warned_missing.contains(key)) {
            try warned_missing.put(key, {});
            try ju.addWarning(allocator, warnings, "FREQUENCY_MISSING_USE_DEFAULT", "/payload/dictionary/frequency", "词条缺少 frequency；排序按 0，不代表真实词频");
        }
        const priority = if (object.get("priority")) |p| try ju.u64Value(ctx, p, "/payload/dictionary/priority") else 0;
        const rule_ref = if (optionalText(object, "rule_id") orelse optionalText(object, "id")) |id|
            id
        else
            try std.fmt.allocPrint(allocator, "dict:{d}", .{index});
        try entries.append(allocator, .{
            .text = key,
            .start = 0,
            .end = length,
            .length = length,
            .frequency = frequency,
            .rank_frequency = frequency orelse 0,
            .missing_frequency = missing_frequency,
            .pos = optionalText(object, "pos"),
            .language = language,
            .word_type = word_type,
            .corpus_id = corpus_id,
            .priority = priority,
            .entry_index = index,
            .origin = "dictionary",
            .rule_ref = rule_ref,
            .dictionary_ref = rule_ref,
        });
    }
}

fn addSymbolChars(allocator: Allocator, symbols: *std.StringHashMap(void), chars: []const u8) !void {
    var index = TextIndex.build(allocator, chars) catch return error.InvalidUtf8;
    defer index.deinit(allocator);
    for (0..index.length()) |i| try symbols.put(index.slice(i, i + 1), {});
}

fn parseSymbols(ctx: *ju.Context, allocator: Allocator, payload: ju.Object, symbols: *std.StringHashMap(void)) !void {
    for (default_symbols) |char| try symbols.put(char, {});
    if (payload.get("disable_default_symbols")) |value| {
        if (value == .bool and value.bool) symbols.clearRetainingCapacity();
    }
    const explicit = payload.get("symbols") orelse payload.get("symbol_chars") orelse payload.get("symbol_set");
    if (explicit) |value| {
        var chars_value = value;
        if (value == .object and value.object.get("payload") != null) chars_value = value.object.get("payload").?;
        if (chars_value == .object) chars_value = chars_value.object.get("chars") orelse return ctx.fail("SYMBOL_SET_INVALID", "符号对象缺少 chars", "/payload/symbols/chars");
        const array = switch (chars_value) {
            .array => |array| array,
            else => return ctx.fail("SYMBOL_SET_INVALID", "symbols 必须是字符串数组或含 chars 的对象", "/payload/symbols"),
        };
        for (array.items) |item| {
            const chars = switch (item) {
                .string => |text| text,
                else => return ctx.fail("SYMBOL_SET_INVALID", "符号必须是字符串", "/payload/symbols"),
            };
            addSymbolChars(allocator, symbols, chars) catch return ctx.fail("SYMBOL_SET_INVALID", "符号不是合法 UTF-8", "/payload/symbols");
        }
    }
}

fn isSymbol(symbols: *const std.StringHashMap(void), text: TextIndex, start: usize) bool {
    const char = text.slice(start, start + 1);
    return symbols.contains(char);
}

fn codepointAt(text: TextIndex, position: usize) u21 {
    return std.unicode.utf8Decode(text.slice(position, position + 1)) catch unreachable;
}

/// Unicode whitespace is kept as an explicit one-code-point unknown unit.
/// The first version does not merge spaces or infer paragraph semantics.
fn isWhitespaceCodepoint(codepoint: u21) bool {
    return switch (codepoint) {
        0x09...0x0D,
        0x20,
        0x85,
        0xA0,
        0x1680,
        0x2000...0x200A,
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
        => true,
        else => false,
    };
}

fn isControlCodepoint(codepoint: u21) bool {
    return codepoint < 0x20 or (codepoint >= 0x7F and codepoint <= 0x9F);
}

fn isWhitespace(text: TextIndex, position: usize) bool {
    return isWhitespaceCodepoint(codepointAt(text, position));
}

fn isControl(text: TextIndex, position: usize) bool {
    return isControlCodepoint(codepointAt(text, position));
}

fn isCombiningMark(codepoint: u21) bool {
    return (codepoint >= 0x0300 and codepoint <= 0x036F) or
        (codepoint >= 0x1AB0 and codepoint <= 0x1AFF) or
        (codepoint >= 0x1DC0 and codepoint <= 0x1DFF) or
        (codepoint >= 0x20D0 and codepoint <= 0x20FF) or
        (codepoint >= 0xFE20 and codepoint <= 0xFE2F);
}

fn isUnicodeSymbol(codepoint: u21) bool {
    return switch (codepoint) {
        0x0024,
        0x002B,
        0x003C,
        0x003D,
        0x003E,
        0x005E,
        0x0060,
        0x007C,
        0x007E,
        0x00A2...0x00A9,
        0x00AC,
        0x00AE,
        0x00AF,
        0x00B0...0x00B1,
        0x00B6,
        0x00D7,
        0x00F7,
        0x20A0...0x20CF,
        0x2100...0x214F,
        0x2190...0x2BFF,
        0x1F000...0x1FAFF,
        => true,
        else => false,
    };
}

fn isUnicodePunctuation(codepoint: u21) bool {
    return switch (codepoint) {
        0x0021...0x0023,
        0x0025...0x002A,
        0x002C...0x002F,
        0x003A...0x003B,
        0x003F...0x0040,
        0x005B...0x005D,
        0x005F,
        0x007B,
        0x007D,
        0x00A1,
        0x00A7...0x00AB,
        0x00B7...0x00BF,
        0x2010...0x203F,
        0x2040...0x206F,
        0x3001...0x303F,
        0xFE10...0xFE1F,
        0xFE30...0xFE4F,
        0xFE50...0xFE6F,
        => true,
        else => false,
    };
}

fn characterCategory(text: TextIndex, position: usize, symbols: *const std.StringHashMap(void)) []const u8 {
    if (isSymbol(symbols, text, position)) return "punctuation";
    if (isWhitespace(text, position)) return "whitespace";
    if (isControl(text, position)) return "control";
    const codepoint = codepointAt(text, position);
    if (isCombiningMark(codepoint)) return "combining";
    if (isUnicodeSymbol(codepoint)) return "symbol";
    if (isUnicodePunctuation(codepoint)) return "punctuation";
    return "text";
}

fn isWordCharacter(text: TextIndex, position: usize, symbols: *const std.StringHashMap(void)) bool {
    const category = characterCategory(text, position, symbols);
    return std.mem.eql(u8, category, "text") or std.mem.eql(u8, category, "combining");
}

fn newWordCategoryEligible(category: []const u8) bool {
    return std.mem.eql(u8, category, "text") or std.mem.eql(u8, category, "combining");
}

/// Append one contiguous unknown occurrence to its stable text group.
/// Single-code-point occurrences are filtered only when the run is closed,
/// so adjacent default char-mode tokens still form one pending candidate.
fn appendNewWordOccurrence(allocator: Allocator, groups: *std.ArrayList(NewWord), occurrence: NewWord) !void {
    if (occurrence.last <= occurrence.first + 1) return;
    for (groups.items) |*group| {
        if (std.mem.eql(u8, group.text, occurrence.text)) {
            group.count += 1;
            group.last = occurrence.last;
            for (occurrence.token_indexes.items) |index| try group.token_indexes.append(allocator, index);
            return;
        }
    }
    var indexes = std.ArrayList(usize).empty;
    for (occurrence.token_indexes.items) |index| try indexes.append(allocator, index);
    try groups.append(allocator, .{
        .text = occurrence.text,
        .count = 1,
        .first = occurrence.first,
        .last = occurrence.last,
        .token_indexes = indexes,
    });
}

fn flushPendingNewWord(allocator: Allocator, groups: *std.ArrayList(NewWord), pending: *?NewWord) !void {
    if (pending.*) |*occurrence| {
        try appendNewWordOccurrence(allocator, groups, occurrence.*);
        occurrence.token_indexes.deinit(allocator);
        pending.* = null;
    }
}

fn forcedBoundaryAt(forced_cuts: []const usize, position: usize) bool {
    for (forced_cuts) |cut_position| if (cut_position == position) return true;
    return false;
}

fn candidateCrossesSymbol(text: TextIndex, start: usize, end: usize, symbols: *const std.StringHashMap(void), forced_cuts: []const usize) bool {
    var position = start;
    while (position < end) : (position += 1) {
        if (!isWordCharacter(text, position, symbols)) return true;
    }
    for (forced_cuts) |cut_position| {
        if (cut_position > start and cut_position < end) return true;
    }
    return false;
}

fn hasKnownWordAt(text: TextIndex, position: usize, entries: []Candidate, symbols: *const std.StringHashMap(void), forced_cuts: []const usize) bool {
    const remaining = text.length() - position;
    for (entries) |entry| {
        if (entry.length > remaining) continue;
        if (!std.mem.eql(u8, text.slice(position, position + entry.length), entry.text)) continue;
        if (candidateCrossesSymbol(text, position, position + entry.length, symbols, forced_cuts)) continue;
        return true;
    }
    return false;
}

fn bucket(candidate: Candidate) Bucket {
    return .{
        .language = candidate.language orelse "unknown",
        .word_type = candidate.word_type orelse "unknown",
        .corpus_id = candidate.corpus_id orelse "unknown",
    };
}

fn sameBucket(left: Candidate, right: Candidate) bool {
    const a = bucket(left);
    const b = bucket(right);
    return std.mem.eql(u8, a.language, b.language) and
        std.mem.eql(u8, a.word_type, b.word_type) and
        std.mem.eql(u8, a.corpus_id, b.corpus_id);
}

const RuleRuntime = struct {
    rules: []const Rule,
    hits: *std.ArrayList(RuleHit),
    forced_cuts: *std.ArrayList(usize),
    enabled: bool = true,
    record_hits: bool = true,
    last_cut: bool = false,
    last_mark: ?Value = null,
    last_rule_ref: ?[]const u8 = null,
};

fn recordForcedCut(allocator: Allocator, runtime: *RuleRuntime, position: usize) !void {
    for (runtime.forced_cuts.items) |existing| if (existing == position) return;
    try runtime.forced_cuts.append(allocator, position);
}

fn operandListContains(object: ju.Object, keys: []const []const u8, text: []const u8) bool {
    for (keys) |key| {
        const value = object.get(key) orelse continue;
        switch (value) {
            .string => |candidate| {
                if (std.mem.eql(u8, candidate, text)) return true;
            },
            .array => |array| {
                for (array.items) |item| if (item == .string and std.mem.eql(u8, item.string, text)) return true;
            },
            else => {},
        }
    }
    return false;
}

fn charInContains(object: ju.Object, keys: []const []const u8, char: []const u8) bool {
    for (keys) |key| {
        const value = object.get(key) orelse continue;
        switch (value) {
            .string => |candidate| {
                var view = std.unicode.Utf8View.init(candidate) catch continue;
                var iterator = view.iterator();
                while (iterator.nextCodepointSlice()) |piece| {
                    if (std.mem.eql(u8, piece, char)) return true;
                }
            },
            .array => |array| {
                for (array.items) |item| {
                    if (item != .string) continue;
                    var view = std.unicode.Utf8View.init(item.string) catch continue;
                    var iterator = view.iterator();
                    while (iterator.nextCodepointSlice()) |piece| {
                        if (std.mem.eql(u8, piece, char)) return true;
                    }
                }
            },
            else => {},
        }
    }
    return false;
}

fn utf8CodepointCount(value: []const u8) usize {
    var view = std.unicode.Utf8View.init(value) catch return 0;
    var iterator = view.iterator();
    var count: usize = 0;
    while (iterator.nextCodepointSlice() != null) count += 1;
    return count;
}

fn textInContains(object: ju.Object, keys: []const []const u8, text: TextIndex, position: usize) bool {
    for (keys) |key| {
        const value = object.get(key) orelse continue;
        switch (value) {
            .string => |candidate| {
                const length = utf8CodepointCount(candidate);
                if (length == 0 or position + length > text.length()) continue;
                if (std.mem.eql(u8, text.slice(position, position + length), candidate)) return true;
            },
            .array => |array| {
                for (array.items) |item| {
                    if (item != .string) continue;
                    const candidate = item.string;
                    const length = utf8CodepointCount(candidate);
                    if (length == 0 or position + length > text.length()) continue;
                    if (std.mem.eql(u8, text.slice(position, position + length), candidate)) return true;
                }
            },
            else => {},
        }
    }
    return false;
}

fn jsonUsize(value: Value) ?usize {
    const number = switch (value) {
        .integer => |integer| if (integer >= 0) @as(u64, @intCast(integer)) else return null,
        .string, .number_string => |text| std.fmt.parseInt(u64, text, 10) catch return null,
        else => return null,
    };
    if (number > std.math.maxInt(usize)) return null;
    return @intCast(number);
}

fn ruleMatchLength(rule: Rule) usize {
    if (rule.length) |length| return length;
    for (rule.actions) |action| {
        if (std.mem.eql(u8, action.op, "add_candidate")) {
            if (action.object.get("length")) |value| return jsonUsize(value) orelse 1;
            if (action.object.get("text")) |value| return utf8CodepointCount(value.string);
        }
        if (std.mem.eql(u8, action.op, "boundary")) {
            if (action.object.get("length")) |value| return jsonUsize(value) orelse 1;
            return 1;
        }
    }
    return 1;
}

fn conditionMatches(condition: Condition, text: TextIndex, position: usize, match_length: usize) bool {
    const object = condition.object;
    if (std.mem.eql(u8, condition.op, "at_start")) {
        const expected = if (object.get("value")) |value| value == .bool and value.bool else true;
        return (position == 0) == expected;
    }
    if (std.mem.eql(u8, condition.op, "at_end")) {
        if (object.get("length")) |length_value| {
            const length = jsonUsize(length_value) orelse return false;
            return position + length == text.length();
        }
        const expected = if (object.get("value")) |value| value == .bool and value.bool else true;
        return (position + match_length == text.length()) == expected;
    }
    if (std.mem.eql(u8, condition.op, "char_in")) {
        if (position >= text.length()) return false;
        return charInContains(object, &.{ "value", "values", "chars" }, text.slice(position, position + 1));
    }
    if (std.mem.eql(u8, condition.op, "text_in")) {
        if (textInContains(object, &.{ "value", "values", "texts" }, text, position)) return true;
        const value = object.get("length");
        const length: usize = if (value) |v| switch (v) {
            .integer => |n| if (n > 0) @intCast(n) else 1,
            else => 1,
        } else return false;
        if (position + length > text.length()) return false;
        return operandListContains(object, &.{ "value", "values", "texts" }, text.slice(position, position + length));
    }
    if (std.mem.eql(u8, condition.op, "match_range")) {
        const value = object.get("value") orelse object.get("range") orelse object.get("span");
        var start: usize = 0;
        var end: usize = text.length();
        if (value) |range| {
            if (range == .array and range.array.items.len == 2) {
                start = jsonUsize(range.array.items[0]) orelse return false;
                end = jsonUsize(range.array.items[1]) orelse return false;
            }
        } else {
            if (object.get("start")) |v| start = jsonUsize(v) orelse return false;
            if (object.get("end") orelse object.get("max")) |v| end = jsonUsize(v) orelse return false;
            if (object.get("min")) |v| start = jsonUsize(v) orelse return false;
        }
        return position >= start and position < end;
    }
    return false;
}

const RuleApplication = struct {
    stopped: bool = false,
    cut: bool = false,
    mark: ?Value = null,
    emit_length: ?usize = null,
    pos: ?[]const u8 = null,
    word_type: ?[]const u8 = null,
    rule_ref: ?[]const u8 = null,
    priority: u64 = 0,
    frequency: ?u64 = null,
    hit_end: usize = 1,
};

fn applyRules(
    ctx: *ju.Context,
    allocator: Allocator,
    text: TextIndex,
    position: usize,
    runtime: *RuleRuntime,
    stats: *Stats,
) !RuleApplication {
    var application = RuleApplication{};
    runtime.last_cut = false;
    runtime.last_mark = null;
    runtime.last_rule_ref = null;
    if (!runtime.enabled) return application;
    for (runtime.rules) |rule| {
        if (!rule.enabled) continue;
        stats.rule_match_count += 1;
        if (stats.rule_match_count > stats.rule_match_limit) {
            return ctx.fail("LIMIT_EXCEEDED", "规则匹配次数超过上限", "/payload/profile/max_rule_matches");
        }
        var matched = true;
        for (rule.conditions) |condition| {
            if (!conditionMatches(condition, text, position, ruleMatchLength(rule))) {
                matched = false;
                break;
            }
        }
        if (!matched) continue;
        var stopped = rule.stop_on_match;
        var action_count: usize = 0;
        for (rule.actions) |action| {
            action_count += 1;
            if (std.mem.eql(u8, action.op, "stop") or std.mem.eql(u8, action.op, "stop_on_match")) {
                stopped = true;
            } else if (std.mem.eql(u8, action.op, "cut")) {
                application.cut = true;
                try recordForcedCut(allocator, runtime, position + 1);
            } else if (std.mem.eql(u8, action.op, "boundary")) {
                const length = if (action.object.get("length")) |value| jsonUsize(value) orelse 0 else 1;
                if (length == 0 or position + length > text.length()) {
                    return ctx.fail("RULE_BOUNDARY_OUT_OF_BOUNDS", "规则边界越过文本", action.path);
                }
                application.cut = true;
                application.hit_end = @max(application.hit_end, length);
                if (position + length < text.length()) try recordForcedCut(allocator, runtime, position + length);
            } else if (std.mem.eql(u8, action.op, "mark")) {
                application.mark = action.object.get("mark") orelse
                    action.object.get("value") orelse action.object.get("name");
            } else if (std.mem.eql(u8, action.op, "add_candidate")) {
                var length: usize = 0;
                if (action.object.get("length")) |value| {
                    length = jsonUsize(value) orelse 0;
                } else if (action.object.get("text")) |literal| {
                    const literal_text = literal.string;
                    length = utf8CodepointCount(literal_text);
                    if (length == 0 or position + length > text.length() or
                        !std.mem.eql(u8, text.slice(position, position + length), literal_text))
                    {
                        return ctx.fail("RULE_MATCH_INVALID", "规则候选 text 与当前输入不匹配", action.path);
                    }
                }
                if (length == 0 or position + length > text.length()) {
                    return ctx.fail("RULE_CANDIDATE_OUT_OF_BOUNDS", "规则候选长度为 0 或越过文本边界", action.path);
                }
                application.emit_length = length;
                application.hit_end = @max(application.hit_end, length);
                application.pos = optionalText(action.object, "pos") orelse application.pos;
                application.word_type = optionalText(action.object, "word_type") orelse application.word_type;
                if (action.object.get("frequency")) |frequency| {
                    application.frequency = try ju.u64Value(ctx, frequency, action.path);
                }
                if (action.object.get("priority")) |priority| {
                    application.priority = try ju.u64Value(ctx, priority, action.path);
                }
                if (action.object.get("cut")) |cut| {
                    if (cut == .bool and cut.bool) application.cut = true;
                }
            }
        }
        if (application.pos == null) application.pos = rule.pos;
        if (application.word_type == null) application.word_type = rule.word_type;
        application.rule_ref = rule.id;
        if (application.priority == 0) application.priority = rule.priority;
        if (rule.length) |length| application.emit_length = length;
        runtime.last_cut = application.cut;
        runtime.last_mark = application.mark;
        runtime.last_rule_ref = rule.id;
        if (runtime.record_hits) {
            stats.rule_hit_count += 1;
            try runtime.hits.append(allocator, .{
                .rule = rule,
                .start = position,
                .end = position + application.hit_end,
                .stopped = stopped,
                .action_count = action_count,
                .candidate_count = if (application.emit_length != null) 1 else 0,
            });
        }
        if (stopped) {
            application.stopped = true;
            break;
        }
    }
    return application;
}

fn candidatesAt(
    ctx: *ju.Context,
    allocator: Allocator,
    text: TextIndex,
    position: usize,
    entries: []Candidate,
    symbols: *const std.StringHashMap(void),
    options: Options,
    warnings: *ju.Array,
    stats: *Stats,
    runtime: *RuleRuntime,
) !std.ArrayList(Candidate) {
    var candidates = std.ArrayList(Candidate).empty;
    errdefer candidates.deinit(allocator);
    stats.query_count += 1;
    const rule_application = try applyRules(ctx, allocator, text, position, runtime, stats);
    if (isSymbol(symbols, text, position)) {
        try candidates.append(allocator, .{
            .text = text.slice(position, position + 1),
            .start = position,
            .end = position + 1,
            .length = 1,
            .frequency = 0,
            .rank_frequency = 0,
            .missing_frequency = false,
            .pos = "标点",
            .language = null,
            .word_type = "symbol",
            .corpus_id = null,
            .priority = 100,
            .entry_index = 0,
            .origin = "symbol",
            .rule_ref = rule_application.rule_ref orelse "symbols.basic",
            .cut = true,
            .mark = rule_application.mark,
            .category = "punctuation",
        });
        stats.candidate_count += 1;
        return candidates;
    }

    const remaining = text.length() - position;
    for (entries) |entry| {
        if (entry.length > remaining) continue;
        const source_bytes = text.slice(position, position + entry.length);
        if (!std.mem.eql(u8, source_bytes, entry.text)) continue;
        if (candidateCrossesSymbol(text, position, position + entry.length, symbols, runtime.forced_cuts.items)) continue;
        var candidate = entry;
        candidate.start = position;
        candidate.end = position + entry.length;
        candidate.text = source_bytes;
        candidate.whitespace = isWhitespace(text, position);
        candidate.control = isControl(text, position);
        candidate.mark = rule_application.mark;
        candidate.cut = candidate.cut or rule_application.cut;
        candidate.category = characterCategory(text, position, symbols);
        try candidates.append(allocator, candidate);
        stats.candidate_count += 1;
        if (candidates.items.len > options.limits.max_candidates_per_position) {
            return ctx.fail("LIMIT_EXCEEDED", "当前位置候选数超过上限", "/payload/profile/max_candidates_per_position");
        }
    }

    if (rule_application.emit_length) |length| {
        if (length > remaining or candidateCrossesSymbol(text, position, position + length, symbols, runtime.forced_cuts.items)) {
            return ctx.fail("RULE_ACTION_INVALID", "规则候选越过文本或符号边界", "/payload/rules/actions");
        }
        const already_present = for (candidates.items) |candidate| {
            if (candidate.length == length) break true;
        } else false;
        if (!already_present) {
            try candidates.append(allocator, .{
                .text = text.slice(position, position + length),
                .start = position,
                .end = position + length,
                .length = length,
                .frequency = rule_application.frequency,
                .rank_frequency = rule_application.frequency orelse 0,
                .missing_frequency = rule_application.frequency == null,
                .pos = rule_application.pos,
                .language = null,
                .word_type = rule_application.word_type orelse "rule",
                .corpus_id = null,
                .priority = rule_application.priority,
                .entry_index = std.math.maxInt(usize),
                .origin = "rule",
                .rule_ref = rule_application.rule_ref,
                .cut = rule_application.cut,
                .mark = rule_application.mark,
            });
            stats.candidate_count += 1;
        } else {
            for (candidates.items) |*candidate| {
                if (candidate.length == length) {
                    if (rule_application.emit_length != null) {
                        if (rule_application.rule_ref) |rule_ref| candidate.rule_ref = rule_ref;
                        candidate.origin = "rule";
                    }
                    if (rule_application.pos) |pos| candidate.pos = pos;
                    if (rule_application.word_type) |word_type| candidate.word_type = word_type;
                    candidate.priority = @max(candidate.priority, rule_application.priority);
                    candidate.cut = candidate.cut or rule_application.cut;
                    candidate.mark = rule_application.mark;
                }
            }
        }
    }

    var compare_frequency = true;
    if (candidates.items.len > 1) {
        for (candidates.items[1..]) |candidate| {
            if (!sameBucket(candidates.items[0], candidate)) {
                compare_frequency = false;
                if (std.mem.eql(u8, options.cross_bucket_policy, "error")) {
                    return ctx.fail("INCOMPARABLE_FREQUENCY", "候选频率跨语言、类型或语料桶，未配置可比规则", "/payload/frequency_policy/bucket_fields");
                }
                try ju.addWarning(allocator, warnings, "FREQUENCY_BUCKET_DEGRADED", "/payload/frequency_policy", "跨桶候选未直接比较词频，已按优先级、长度和稳定键排序");
                break;
            }
        }
    }
    std.mem.sort(Candidate, candidates.items, SortContext{ .compare_frequency = compare_frequency }, SortContext.lessThan);
    return candidates;
}

const Stats = struct {
    candidate_count: u64 = 0,
    query_count: u64 = 0,
    step_count: u64 = 0,
    backtrack_count: u64 = 0,
    rule_match_count: u64 = 0,
    rule_hit_count: u64 = 0,
    rule_match_limit: u64 = 10_000_000,
};

fn jsonU64(allocator: Allocator, value: u64) !Value {
    if (value <= ju.MAX_SAFE_INTEGER) return ju.integer(value);
    return ju.numberString(allocator, value);
}

fn tokenValue(allocator: Allocator, index: usize, decision: Decision, text: TextIndex, options: Options) !Value {
    var token = ju.Object.empty;
    const token_id = try std.fmt.allocPrint(allocator, "tok-{d}-{d}", .{ decision.start, decision.end });
    try ju.put(allocator, &token, "index", ju.integer(index));
    try ju.put(allocator, &token, "token_id", ju.string(token_id));
    try ju.put(allocator, &token, "text", ju.string(text.slice(decision.start, decision.end)));
    try ju.put(allocator, &token, "start", ju.integer(decision.start));
    try ju.put(allocator, &token, "end", ju.integer(decision.end));
    try ju.put(allocator, &token, "length", ju.integer(decision.end - decision.start));
    try ju.put(allocator, &token, "utf8_start", ju.integer(text.utf8At(decision.start)));
    try ju.put(allocator, &token, "utf8_end", ju.integer(text.utf8At(decision.end)));
    try ju.put(allocator, &token, "is_symbol", ju.boolean(decision.symbol));
    try ju.put(allocator, &token, "origin", ju.string(decision.origin));
    try ju.put(allocator, &token, "unknown", ju.boolean(decision.unknown));
    try ju.put(allocator, &token, "cut", ju.boolean(decision.cut));
    try ju.put(allocator, &token, "is_whitespace", ju.boolean(decision.whitespace));
    try ju.put(allocator, &token, "is_control", ju.boolean(decision.control));
    try ju.put(allocator, &token, "category", ju.string(decision.category));
    if (decision.mark) |mark| try ju.put(allocator, &token, "mark", mark);
    if (decision.candidate) |candidate| {
        if (options.pos) try ju.put(allocator, &token, "pos", if (candidate.pos) |pos| ju.string(pos) else Value.null);
        try ju.put(allocator, &token, "frequency", if (candidate.frequency) |frequency| try jsonU64(allocator, frequency) else Value.null);
        try ju.put(allocator, &token, "dictionary_frequency", if (candidate.frequency) |frequency| try jsonU64(allocator, frequency) else Value.null);
        try ju.put(allocator, &token, "rank_frequency", try jsonU64(allocator, candidate.rank_frequency));
        try ju.put(allocator, &token, "frequency_source", ju.string(if (candidate.missing_frequency) "default_zero" else "dictionary"));
        try ju.put(allocator, &token, "frequency_status", ju.string(if (candidate.missing_frequency) "defaulted" else if (candidate.language == null or candidate.word_type == null or candidate.corpus_id == null) "uncalibrated" else "ok"));
        try ju.put(allocator, &token, "language", if (candidate.language) |v| ju.string(v) else Value.null);
        try ju.put(allocator, &token, "word_type", if (candidate.word_type) |v| ju.string(v) else Value.null);
        try ju.put(allocator, &token, "corpus_id", if (candidate.corpus_id) |v| ju.string(v) else Value.null);
        var refs = ju.Array.init(allocator);
        if (std.mem.eql(u8, decision.origin, "dictionary")) {
            if (candidate.dictionary_ref) |rule_ref| try refs.append(ju.string(rule_ref));
        } else if (decision.rule_ref orelse candidate.rule_ref) |rule_ref| {
            try refs.append(ju.string(rule_ref));
        }
        try ju.put(allocator, &token, "rule_refs", .{ .array = refs });
        if (decision.unknown) {
            try ju.put(allocator, &token, "rank_frequency", Value.null);
            try ju.put(allocator, &token, "dictionary_frequency", Value.null);
        }
    } else {
        if (options.pos) try ju.put(allocator, &token, "pos", Value.null);
        try ju.put(allocator, &token, "frequency", Value.null);
        try ju.put(allocator, &token, "dictionary_frequency", Value.null);
        try ju.put(allocator, &token, "rank_frequency", Value.null);
        try ju.put(allocator, &token, "frequency_source", ju.string("not_available"));
        try ju.put(allocator, &token, "frequency_status", ju.string("missing"));
        var refs = ju.Array.init(allocator);
        if (decision.rule_ref) |rule_ref| try refs.append(ju.string(rule_ref));
        try ju.put(allocator, &token, "rule_refs", .{ .array = refs });
    }
    if (options.hierarchy) {
        var hierarchy = ju.Object.empty;
        try ju.put(allocator, &hierarchy, "small", .{ .array = ju.Array.init(allocator) });
        try ju.put(allocator, &hierarchy, "same", .{ .array = ju.Array.init(allocator) });
        try ju.put(allocator, &hierarchy, "large", .{ .array = ju.Array.init(allocator) });
        try ju.put(allocator, &hierarchy, "status", ju.string("missing"));
        try ju.put(allocator, &token, "hierarchy", .{ .object = hierarchy });
    }
    return .{ .object = token };
}

fn traceCandidate(allocator: Allocator, candidate: Candidate) !Value {
    var item = ju.Object.empty;
    try ju.put(allocator, &item, "text", ju.string(candidate.text));
    try ju.put(allocator, &item, "length", ju.integer(candidate.length));
    try ju.put(allocator, &item, "dictionary_frequency", if (candidate.frequency) |frequency| try jsonU64(allocator, frequency) else Value.null);
    try ju.put(allocator, &item, "rank_frequency", try jsonU64(allocator, candidate.rank_frequency));
    try ju.put(allocator, &item, "frequency_status", ju.string(if (candidate.missing_frequency) "defaulted" else "ok"));
    try ju.put(allocator, &item, "rank_reason", ju.string("frequency_desc_then_priority_length_key"));
    return .{ .object = item };
}

fn addUnknownWarning(ctx: *ju.Context, allocator: Allocator, warnings: *ju.Array, run: bool, warned: *std.StringHashMap(void)) !void {
    const code = if (run) "UNKNOWN_RUN" else "UNKNOWN_CHARACTER";
    if (warned.contains(code)) return;
    try warned.put(code, {});
    try ju.addWarning(allocator, warnings, code, "/payload/text", if (run) "未登录连续片段已在符号、空白、控制字符或已知词边界停止" else "未登录字符已逐字保留");
    _ = ctx;
}

/// Segment source text using inline dictionary knowledge and the documented baseline.
pub fn segmentCommand(ctx: *ju.Context, allocator: Allocator, payload: Value) !Value {
    const object = try ju.requireObject(ctx, payload, "/payload");
    const source = try ju.requireString(ctx, object, "text", "/payload/text");
    const options = try parseOptions(ctx, allocator, object);
    const rules = try parseRules(ctx, allocator, object.get("rules") orelse object.get("rule_set"));
    defer freeRules(allocator, rules);
    if (rules.len > options.limits.max_rules) {
        return ctx.fail("LIMIT_EXCEEDED", "规则数量超过 max_rules", "/payload/profile/max_rules");
    }

    var text = TextIndex.build(allocator, source) catch return ctx.fail("TEXT_INVALID_UTF8", "输入不是合法 UTF-8", "/payload/text");
    defer text.deinit(allocator);
    if (text.length() > options.limits.max_text_chars) {
        return ctx.fail("LIMIT_EXCEEDED", "文本码点数超过 max_text_chars", "/payload/profile/max_text_chars");
    }

    var entries = std.ArrayList(Candidate).empty;
    defer entries.deinit(allocator);
    var warnings = ju.Array.init(allocator);
    if (std.mem.eql(u8, options.mode, "strict") and object.get("dictionary") == null and object.get("entries") == null) {
        var missing = ju.Array.init(allocator);
        try missing.append(ju.string("dictionary_snapshot"));
        return ctx.raise(.{
            .code = "KNOWLEDGE_REQUIRED",
            .message = "strict 模式缺少词典知识快照；基础符号规则由内置 A.0 基线提供",
            .path = "/payload/dictionary",
            .missing = .{ .array = missing },
        });
    }
    try parseDictionary(ctx, allocator, object, &entries, &warnings);

    var symbols = std.StringHashMap(void).init(allocator);
    defer symbols.deinit();
    try parseSymbols(ctx, allocator, object, &symbols);

    var stats = Stats{ .rule_match_limit = options.limits.max_rule_matches };
    var decisions = std.ArrayList(Decision).empty;
    defer decisions.deinit(allocator);
    var trace = ju.Array.init(allocator);
    var rule_hits = std.ArrayList(RuleHit).empty;
    defer rule_hits.deinit(allocator);
    var forced_cuts = std.ArrayList(usize).empty;
    defer forced_cuts.deinit(allocator);
    var runtime = RuleRuntime{ .rules = rules, .hits = &rule_hits, .forced_cuts = &forced_cuts };
    var warned_unknown = std.StringHashMap(void).init(allocator);
    defer warned_unknown.deinit();

    if (std.mem.eql(u8, options.path_failure_policy, "strict")) {
        var frames = std.ArrayList(Frame).empty;
        defer {
            for (frames.items) |*frame| frame.candidates.deinit(allocator);
            frames.deinit(allocator);
        }
        var position: usize = 0;
        var new_decision = true;
        while (true) {
            stats.step_count += 1;
            if (stats.step_count > options.limits.max_steps) return ctx.fail("LIMIT_EXCEEDED", "分词步数超过 max_steps", "/payload/profile/max_steps");
            if (position == text.length()) break;
            if (new_decision) {
                const candidates = try candidatesAt(ctx, allocator, text, position, entries.items, &symbols, options, &warnings, &stats, &runtime);
                try frames.append(allocator, .{ .position = position, .candidates = candidates });
                new_decision = false;
            }
            const frame = &frames.items[frames.items.len - 1];
            if (frame.next < frame.candidates.items.len) {
                const candidate = frame.candidates.items[frame.next];
                frame.next += 1;
                try decisions.append(allocator, .{
                    .start = position,
                    .end = candidate.end,
                    .candidate = candidate,
                    .symbol = std.mem.eql(u8, candidate.origin, "symbol"),
                    .unknown = false,
                    .origin = candidate.origin,
                    .cut = candidate.cut,
                    .whitespace = candidate.whitespace,
                    .control = candidate.control,
                    .rule_ref = candidate.rule_ref,
                    .mark = candidate.mark,
                    .category = candidate.category,
                });
                if (options.trace) {
                    var event = ju.Object.empty;
                    try ju.put(allocator, &event, "decision", ju.string("select"));
                    try ju.put(allocator, &event, "start", ju.integer(position));
                    try ju.put(allocator, &event, "candidate", try traceCandidate(allocator, candidate));
                    try trace.append(.{ .object = event });
                }
                position = candidate.end;
                new_decision = true;
            } else {
                if (frames.items.len == 1) return ctx.fail("BACKTRACK_EXHAUSTED", "strict 路径无法形成完整分词结果", "/payload/text");
                var failed = frames.pop().?;
                failed.candidates.deinit(allocator);
                _ = decisions.pop();
                stats.backtrack_count += 1;
                if (stats.backtrack_count > options.limits.max_backtracks) {
                    return ctx.fail("BACKTRACK_LIMIT_REACHED", "回溯次数超过上限；未生成伪完整结果", "/payload/profile/max_backtracks");
                }
                position = frames.items[frames.items.len - 1].position;
                new_decision = false;
                if (options.trace) {
                    var event = ju.Object.empty;
                    try ju.put(allocator, &event, "decision", ju.string("backtrack"));
                    try ju.put(allocator, &event, "position", ju.integer(position));
                    try trace.append(.{ .object = event });
                }
            }
        }
    } else {
        var position: usize = 0;
        while (position < text.length()) {
            stats.step_count += 1;
            if (stats.step_count > options.limits.max_steps) return ctx.fail("LIMIT_EXCEEDED", "分词步数超过 max_steps", "/payload/profile/max_steps");
            var candidates = try candidatesAt(ctx, allocator, text, position, entries.items, &symbols, options, &warnings, &stats, &runtime);
            defer candidates.deinit(allocator);
            if (candidates.items.len > 0) {
                const candidate = candidates.items[0];
                try decisions.append(allocator, .{
                    .start = position,
                    .end = candidate.end,
                    .candidate = candidate,
                    .symbol = std.mem.eql(u8, candidate.origin, "symbol"),
                    .unknown = false,
                    .origin = candidate.origin,
                    .cut = candidate.cut,
                    .whitespace = candidate.whitespace,
                    .control = candidate.control,
                    .rule_ref = candidate.rule_ref,
                    .mark = candidate.mark,
                    .category = candidate.category,
                });
                if (options.trace) {
                    var event = ju.Object.empty;
                    try ju.put(allocator, &event, "decision", ju.string("select"));
                    try ju.put(allocator, &event, "start", ju.integer(position));
                    var all = ju.Array.init(allocator);
                    for (candidates.items) |item| try all.append(try traceCandidate(allocator, item));
                    try ju.put(allocator, &event, "candidates", .{ .array = all });
                    try ju.put(allocator, &event, "selected", ju.string(candidate.text));
                    try trace.append(.{ .object = event });
                }
                position = candidate.end;
            } else {
                const initial_whitespace = isWhitespace(text, position);
                const initial_control = isControl(text, position);
                const category = characterCategory(text, position, &symbols);
                var end = position + 1;
                if (std.mem.eql(u8, options.unknown_mode, "run") and
                    (std.mem.eql(u8, category, "text") or std.mem.eql(u8, category, "combining")))
                {
                    while (end < text.length()) {
                        if (!isWordCharacter(text, end, &symbols)) break;
                        if (forced_cuts.items.len > 0) {
                            var forced_boundary = false;
                            for (forced_cuts.items) |cut_position| if (cut_position == end) {
                                forced_boundary = true;
                                break;
                            };
                            if (forced_boundary) break;
                        }
                        if (hasKnownWordAt(text, end, entries.items, &symbols, forced_cuts.items)) break;
                        end += 1;
                    }
                }
                const run = end - position > 1 and
                    (std.mem.eql(u8, category, "text") or std.mem.eql(u8, category, "combining"));
                try decisions.append(allocator, .{
                    .start = position,
                    .end = end,
                    .candidate = null,
                    .symbol = false,
                    .unknown = true,
                    .origin = if (run) "unknown_run" else "single_char",
                    .whitespace = initial_whitespace,
                    .control = initial_control,
                    .category = category,
                    .cut = runtime.last_cut,
                    .mark = runtime.last_mark,
                    .rule_ref = runtime.last_rule_ref,
                });
                try addUnknownWarning(ctx, allocator, &warnings, run, &warned_unknown);
                position = end;
            }
        }
    }

    var cursor: usize = 0;
    for (decisions.items, 0..) |decision, index| {
        if (decision.start != cursor or decision.end <= decision.start or decision.end > text.length()) {
            return ctx.failDetails("SEGMENTATION_GAP", "内部完整性检查失败：单元未按顺序连续覆盖输入", "/payload/text", .{ .integer = @intCast(index) });
        }
        cursor = decision.end;
    }
    if (cursor != text.length()) {
        return ctx.fail("SEGMENTATION_GAP", "内部完整性检查失败：最后一个单元未到达文本末尾", "/payload/text");
    }

    var tokens = ju.Array.init(allocator);
    var known_count: u64 = 0;
    var unknown_count: u64 = 0;
    var new_words = std.ArrayList(NewWord).empty;
    var pending_new_word: ?NewWord = null;
    defer {
        if (pending_new_word) |*pending| pending.token_indexes.deinit(allocator);
        for (new_words.items) |*word| word.token_indexes.deinit(allocator);
        new_words.deinit(allocator);
    }
    for (decisions.items, 0..) |decision, i| {
        try tokens.append(try tokenValue(allocator, i, decision, text, options));
        if (decision.unknown) {
            unknown_count += 1;
            if (options.new_words and newWordCategoryEligible(decision.category)) {
                if (pending_new_word) |*pending| {
                    if (pending.last == decision.start and !forcedBoundaryAt(forced_cuts.items, decision.start)) {
                        pending.text = text.slice(pending.first, decision.end);
                        pending.last = decision.end;
                        try pending.token_indexes.append(allocator, i);
                    } else {
                        try flushPendingNewWord(allocator, &new_words, &pending_new_word);
                    }
                }
                if (pending_new_word == null) {
                    var indexes = std.ArrayList(usize).empty;
                    try indexes.append(allocator, i);
                    pending_new_word = .{
                        .text = text.slice(decision.start, decision.end),
                        .first = decision.start,
                        .last = decision.end,
                        .token_indexes = indexes,
                    };
                }
            } else {
                try flushPendingNewWord(allocator, &new_words, &pending_new_word);
            }
        } else {
            known_count += 1;
            try flushPendingNewWord(allocator, &new_words, &pending_new_word);
        }
        if (decision.candidate) |candidate| {
            if (candidate.pos == null and std.mem.eql(u8, candidate.origin, "dictionary")) {
                const key = "POS_DATA_MISSING";
                if (!warned_unknown.contains(key)) {
                    try warned_unknown.put(key, {});
                    try ju.addWarning(allocator, &warnings, "POS_DATA_MISSING", "/payload/pos_snapshot", "已选词典词缺少词性；基础分词不受影响");
                }
            }
        }
    }
    try flushPendingNewWord(allocator, &new_words, &pending_new_word);

    if (options.hierarchy) {
        try ju.addWarning(allocator, &warnings, "HIERARCHY_PARTIAL", "/payload/hierarchy_snapshot", "未提供可查询的小/同/大层级；已标记 missing，未推断层级");
    }

    std.mem.sort(NewWord, new_words.items, {}, NewWord.lessThan);
    var new_word_values = ju.Array.init(allocator);
    for (new_words.items) |word| {
        if (new_word_values.items.len >= options.limits.max_new_word_candidates) {
            try ju.addWarning(allocator, &warnings, "NEW_WORD_CANDIDATE_LIMIT", "/payload/profile/max_new_word_candidates", "新词候选数量达到上限；其余候选未输出，正式分词未受影响");
            break;
        }
        var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(word.text, &digest, .{});
        const hex = std.fmt.bytesToHex(digest[0..12], .lower);
        const candidate_id = try std.fmt.allocPrint(allocator, "nwc-{s}", .{hex});
        const effect_id = try std.fmt.allocPrint(allocator, "effect-{s}", .{hex});
        var item = ju.Object.empty;
        try ju.put(allocator, &item, "candidate_id", ju.string(candidate_id));
        try ju.put(allocator, &item, "record_id", ju.string(candidate_id));
        try ju.put(allocator, &item, "kind", ju.string("new_word.candidate"));
        try ju.put(allocator, &item, "text", ju.string(word.text));
        try ju.put(allocator, &item, "count", ju.integer(word.count));
        try ju.put(allocator, &item, "first_start", ju.integer(word.first));
        try ju.put(allocator, &item, "last_end", ju.integer(word.last));
        try ju.put(allocator, &item, "first_token_index", ju.integer(word.token_indexes.items[0]));
        try ju.put(allocator, &item, "last_token_index", ju.integer(word.token_indexes.items[word.token_indexes.items.len - 1]));
        var indexes = ju.Array.init(allocator);
        for (word.token_indexes.items) |index| try indexes.append(ju.integer(index));
        try ju.put(allocator, &item, "token_indexes", .{ .array = indexes });
        try ju.put(allocator, &item, "source", ju.string("unknown_segment"));
        try ju.put(allocator, &item, "status", ju.string("pending_review"));
        try ju.put(allocator, &item, "automatically_activated", ju.boolean(false));
        try ju.put(allocator, &item, "effect", ju.string("append.candidate"));
        try ju.put(allocator, &item, "effect_id", ju.string(effect_id));
        try new_word_values.append(.{ .object = item });
    }

    var result = ju.Object.empty;
    try ju.put(allocator, &result, "status", ju.string("success"));
    try ju.put(allocator, &result, "text", ju.string(source));
    try ju.put(allocator, &result, "text_length", ju.integer(text.length()));
    try ju.put(allocator, &result, "tokens", .{ .array = tokens });
    try ju.put(allocator, &result, "sentences", .{ .array = ju.Array.init(allocator) });
    try ju.put(allocator, &result, "new_word_candidates", .{ .array = new_word_values });
    try ju.put(allocator, &result, "warnings", .{ .array = warnings });
    if (rules.len > 0) {
        var hits = ju.Array.init(allocator);
        for (rule_hits.items) |hit| {
            var item = ju.Object.empty;
            try ju.put(allocator, &item, "rule_id", ju.string(hit.rule.id));
            try ju.put(allocator, &item, "layer", ju.integer(hit.rule.layer));
            try ju.put(allocator, &item, "priority", try jsonU64(allocator, hit.rule.priority));
            try ju.put(allocator, &item, "rule_path", ju.string(hit.rule.path));
            try ju.put(allocator, &item, "start", ju.integer(hit.start));
            try ju.put(allocator, &item, "end", ju.integer(hit.end));
            try ju.put(allocator, &item, "stopped", ju.boolean(hit.stopped));
            try ju.put(allocator, &item, "stop_on_match", ju.boolean(hit.stopped));
            try ju.put(allocator, &item, "action_count", ju.integer(hit.action_count));
            try ju.put(allocator, &item, "candidate_count", ju.integer(hit.candidate_count));
            var action_names = ju.Array.init(allocator);
            for (hit.rule.actions) |action| try action_names.append(ju.string(action.op));
            try ju.put(allocator, &item, "actions", .{ .array = action_names });
            try hits.append(.{ .object = item });
        }
        try ju.put(allocator, &result, "rule_hits", .{ .array = hits });
    }
    if (options.trace) try ju.put(allocator, &result, "trace", .{ .array = trace });
    if (options.statistics) {
        var statistics = ju.Object.empty;
        try ju.put(allocator, &statistics, "token_count", ju.integer(decisions.items.len));
        try ju.put(allocator, &statistics, "sentence_count", ju.integer(0));
        try ju.put(allocator, &statistics, "known_count", try jsonU64(allocator, known_count));
        try ju.put(allocator, &statistics, "unknown_count", try jsonU64(allocator, unknown_count));
        try ju.put(allocator, &statistics, "candidate_count", try jsonU64(allocator, stats.candidate_count));
        try ju.put(allocator, &statistics, "query_count", try jsonU64(allocator, stats.query_count));
        try ju.put(allocator, &statistics, "step_count", try jsonU64(allocator, stats.step_count));
        try ju.put(allocator, &statistics, "backtrack_count", try jsonU64(allocator, stats.backtrack_count));
        if (rules.len > 0) {
            try ju.put(allocator, &statistics, "rule_match_count", try jsonU64(allocator, stats.rule_match_count));
            try ju.put(allocator, &statistics, "rule_hit_count", try jsonU64(allocator, stats.rule_hit_count));
        }
        try ju.put(allocator, &result, "statistics", .{ .object = statistics });
    }
    var versions = ju.Object.empty;
    if (object.get("knowledge_refs") orelse object.get("data_refs")) |refs| {
        if (refs == .object) versions = refs.object;
    }
    try ju.put(allocator, &result, "data_versions", .{ .object = versions });
    return .{ .object = result };
}

fn testPayload(a: Allocator, text: []const u8) !ju.Object {
    var payload = ju.Object.empty;
    try ju.put(a, &payload, "text", ju.string(text));
    return payload;
}

fn addTestProfile(a: Allocator, payload: *ju.Object, key: []const u8, value: Value) !void {
    var profile = if (payload.get("profile")) |existing| existing.object else ju.Object.empty;
    try ju.put(a, &profile, key, value);
    try ju.put(a, payload, "profile", .{ .object = profile });
}

fn addTestEntry(a: Allocator, payload: *ju.Object, key: []const u8, frequency: u64) !void {
    var dictionary = if (payload.get("dictionary")) |existing| existing.array else ju.Array.init(a);
    var entry = ju.Object.empty;
    try ju.put(a, &entry, "key", ju.string(key));
    try ju.put(a, &entry, "frequency", ju.integer(frequency));
    try ju.put(a, &entry, "pos", ju.string("名词"));
    try dictionary.append(.{ .object = entry });
    try ju.put(a, payload, "dictionary", .{ .array = dictionary });
}

fn tokenTextsEqual(tokens: ju.Array, expected: []const []const u8) !void {
    try std.testing.expectEqual(expected.len, tokens.items.len);
    for (expected, tokens.items) |expected_text, token| {
        try std.testing.expectEqualStrings(expected_text, token.object.get("text").?.string);
    }
}

test "symbols split each character and preserve code-point offsets" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var payload = ju.Object.empty;
    try ju.put(a, &payload, "text", ju.string("3.14"));
    var ctx = ju.Context{ .allocator = a };
    var result = try segmentCommand(&ctx, a, .{ .object = payload });
    const tokens = result.object.get("tokens").?.array;
    try std.testing.expectEqual(@as(usize, 4), tokens.items.len);
    try std.testing.expectEqualStrings(".", tokens.items[1].object.get("text").?.string);
    try std.testing.expect(tokens.items[1].object.get("is_symbol").?.bool);
    try std.testing.expect(tokens.items[1].object.get("cut").?.bool);
    try std.testing.expectEqualStrings("标点", tokens.items[1].object.get("pos").?.string);
    try std.testing.expectEqualStrings("symbol", tokens.items[1].object.get("origin").?.string);
    try std.testing.expectEqualStrings("tok-1-2", tokens.items[1].object.get("token_id").?.string);
    try std.testing.expectEqual(@as(i64, 1), tokens.items[1].object.get("start").?.integer);
    try std.testing.expectEqual(@as(i64, 1), tokens.items[1].object.get("index").?.integer);
}

test "frequency beats longer dictionary candidate and ties use length" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var payload = ju.Object.empty;
    try ju.put(a, &payload, "text", ju.string("苹果园"));
    var dictionary = ju.Array.init(a);
    inline for (.{ .{ "苹果", @as(u64, 120) }, .{ "苹果园", @as(u64, 1) } }) |entry| {
        var item = ju.Object.empty;
        try ju.put(a, &item, "key", ju.string(entry[0]));
        try ju.put(a, &item, "frequency", ju.integer(entry[1]));
        try dictionary.append(.{ .object = item });
    }
    try ju.put(a, &payload, "dictionary", .{ .array = dictionary });
    var ctx = ju.Context{ .allocator = a };
    var result = try segmentCommand(&ctx, a, .{ .object = payload });
    const tokens = result.object.get("tokens").?.array;
    try std.testing.expectEqualStrings("苹果", tokens.items[0].object.get("text").?.string);
    try std.testing.expectEqualStrings("园", tokens.items[1].object.get("text").?.string);
}

test "equal frequency uses length then stable key order" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var payload = ju.Object.empty;
    try ju.put(a, &payload, "text", ju.string("甲乙丙"));
    var dictionary = ju.Array.init(a);
    for ([_][]const u8{ "甲乙", "甲" }) |key| {
        var item = ju.Object.empty;
        try ju.put(a, &item, "key", ju.string(key));
        try ju.put(a, &item, "frequency", ju.integer(10));
        try dictionary.append(.{ .object = item });
    }
    try ju.put(a, &payload, "dictionary", .{ .array = dictionary });
    var ctx = ju.Context{ .allocator = a };
    const result = try segmentCommand(&ctx, a, .{ .object = payload });
    const tokens = result.object.get("tokens").?.array;
    try std.testing.expectEqualStrings("甲乙", tokens.items[0].object.get("text").?.string);
}

test "unknown run merges only contiguous unknown characters and emits candidates" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var profile = ju.Object.empty;
    try ju.put(a, &profile, "unknown_mode", ju.string("run"));
    var payload = ju.Object.empty;
    try ju.put(a, &payload, "text", ju.string("甲乙、丙丁"));
    try ju.put(a, &payload, "profile", .{ .object = profile });
    var ctx = ju.Context{ .allocator = a };
    const result = try segmentCommand(&ctx, a, .{ .object = payload });
    const tokens = result.object.get("tokens").?.array;
    try std.testing.expectEqual(@as(usize, 3), tokens.items.len);
    try std.testing.expectEqualStrings("甲乙", tokens.items[0].object.get("text").?.string);
    try std.testing.expectEqualStrings("丙丁", tokens.items[2].object.get("text").?.string);
}

test "dictionary words cannot cross symbols and coverage stays contiguous" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var payload = try testPayload(a, "A/B");
    try addTestEntry(a, &payload, "A/B", 100);
    try addTestEntry(a, &payload, "A", 1);
    try addTestEntry(a, &payload, "B", 1);
    var ctx = ju.Context{ .allocator = a };
    const result = try segmentCommand(&ctx, a, .{ .object = payload });
    const tokens = result.object.get("tokens").?.array;
    try tokenTextsEqual(tokens, &.{ "A", "/", "B" });
    try std.testing.expect(!tokens.items[0].object.get("cut").?.bool);
    try std.testing.expect(tokens.items[1].object.get("cut").?.bool);
    try std.testing.expectEqual(@as(i64, 0), tokens.items[0].object.get("start").?.integer);
    try std.testing.expectEqual(@as(i64, 3), tokens.items[2].object.get("end").?.integer);
}

test "unknown run stops at whitespace controls symbols and known words" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var payload = try testPayload(a, "甲乙 丙\t丁已知戊己、庚");
    try addTestProfile(a, &payload, "unknown_mode", ju.string("run"));
    try addTestEntry(a, &payload, "已知", 10);
    var ctx = ju.Context{ .allocator = a };
    const result = try segmentCommand(&ctx, a, .{ .object = payload });
    const tokens = result.object.get("tokens").?.array;
    try tokenTextsEqual(tokens, &.{ "甲乙", " ", "丙", "\t", "丁", "已知", "戊己", "、", "庚" });
    try std.testing.expectEqualStrings("unknown_run", tokens.items[0].object.get("origin").?.string);
    try std.testing.expectEqualStrings("single_char", tokens.items[1].object.get("origin").?.string);
    try std.testing.expect(tokens.items[1].object.get("is_whitespace").?.bool);
    try std.testing.expect(!tokens.items[1].object.get("is_control").?.bool);
    try std.testing.expect(tokens.items[3].object.get("is_whitespace").?.bool);
    try std.testing.expect(tokens.items[3].object.get("is_control").?.bool);
    try std.testing.expectEqualStrings("dictionary", tokens.items[5].object.get("origin").?.string);
    try std.testing.expectEqualStrings("unknown_run", tokens.items[6].object.get("origin").?.string);
    const expected_starts = [_]i64{ 0, 2, 3, 4, 5, 6, 8, 10, 11 };
    const expected_ends = [_]i64{ 2, 3, 4, 5, 6, 8, 10, 11, 12 };
    for (tokens.items, 0..) |token, index| {
        try std.testing.expectEqual(@as(i64, @intCast(index)), token.object.get("index").?.integer);
        try std.testing.expectEqual(expected_starts[index], token.object.get("start").?.integer);
        try std.testing.expectEqual(expected_ends[index], token.object.get("end").?.integer);
    }
}

test "single unknown characters use single_char and null frequencies" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const payload = try testPayload(a, "甲");
    var ctx = ju.Context{ .allocator = a };
    const result = try segmentCommand(&ctx, a, .{ .object = payload });
    const token = result.object.get("tokens").?.array.items[0].object;
    try std.testing.expectEqualStrings("single_char", token.get("origin").?.string);
    try std.testing.expect(token.get("unknown").?.bool);
    try std.testing.expect(token.get("pos").? == .null);
    try std.testing.expect(token.get("frequency").? == .null);
    try std.testing.expect(token.get("rank_frequency").? == .null);
    try std.testing.expect(result.object.get("new_word_candidates").?.array.items.len == 0);
}

test "new word candidates filter single and whitespace and have stable ids" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var payload = try testPayload(a, "甲乙，甲乙 丙");
    try addTestProfile(a, &payload, "unknown_mode", ju.string("run"));
    var ctx = ju.Context{ .allocator = a };
    const first = try segmentCommand(&ctx, a, .{ .object = payload });
    const second = try segmentCommand(&ctx, a, .{ .object = payload });
    const candidates = first.object.get("new_word_candidates").?.array;
    try std.testing.expectEqual(@as(usize, 1), candidates.items.len);
    const candidate = candidates.items[0].object;
    try std.testing.expectEqualStrings("甲乙", candidate.get("text").?.string);
    try std.testing.expectEqual(@as(i64, 2), candidate.get("count").?.integer);
    try std.testing.expectEqual(@as(i64, 0), candidate.get("first_start").?.integer);
    try std.testing.expectEqual(@as(i64, 5), candidate.get("last_end").?.integer);
    try std.testing.expectEqualStrings("pending_review", candidate.get("status").?.string);
    try std.testing.expectEqualStrings("append.candidate", candidate.get("effect").?.string);
    try std.testing.expect(!candidate.get("automatically_activated").?.bool);
    try std.testing.expectEqualStrings("nwc-f73ab1f5c2b9542c9cea7959", candidate.get("candidate_id").?.string);
    try std.testing.expectEqualStrings(candidate.get("candidate_id").?.string, second.object.get("new_word_candidates").?.array.items[0].object.get("candidate_id").?.string);
    try std.testing.expectEqual(@as(usize, 2), candidate.get("token_indexes").?.array.items.len);
}

test "declarative rules execute conditions actions priority and stop_on_match" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var payload = try testPayload(a, "指令甲乙");
    var condition = ju.Object.empty;
    try ju.put(a, &condition, "op", ju.string("text_in"));
    try ju.put(a, &condition, "value", ju.string("指令"));
    var conditions = ju.Array.init(a);
    try conditions.append(.{ .object = condition });
    var action = ju.Object.empty;
    try ju.put(a, &action, "op", ju.string("add_candidate"));
    try ju.put(a, &action, "length", ju.integer(2));
    var mark = ju.Object.empty;
    try ju.put(a, &mark, "op", ju.string("mark"));
    try ju.put(a, &mark, "value", ju.string("instruction"));
    var actions = ju.Array.init(a);
    try actions.append(.{ .object = action });
    try actions.append(.{ .object = mark });
    var rule = ju.Object.empty;
    try ju.put(a, &rule, "rule_id", ju.string("layer1.instruction"));
    try ju.put(a, &rule, "priority", ju.integer(100));
    try ju.put(a, &rule, "stop_on_match", ju.boolean(true));
    try ju.put(a, &rule, "pos", ju.string("动词"));
    try ju.put(a, &rule, "word_type", ju.string("instruction"));
    try ju.put(a, &rule, "conditions", .{ .array = conditions });
    try ju.put(a, &rule, "actions", .{ .array = actions });
    var rules_array = ju.Array.init(a);
    try rules_array.append(.{ .object = rule });
    var layer = ju.Object.empty;
    try ju.put(a, &layer, "layer", ju.integer(1));
    try ju.put(a, &layer, "rules", .{ .array = rules_array });
    var layers = ju.Array.init(a);
    try layers.append(.{ .object = layer });
    var rules = ju.Object.empty;
    try ju.put(a, &rules, "layers", .{ .array = layers });
    try ju.put(a, &payload, "rules", .{ .object = rules });
    try addTestEntry(a, &payload, "指令", 999);
    try addTestProfile(a, &payload, "unknown_mode", ju.string("run"));

    var ctx = ju.Context{ .allocator = a };
    const result = try segmentCommand(&ctx, a, .{ .object = payload });
    const tokens = result.object.get("tokens").?.array;
    try tokenTextsEqual(tokens, &.{ "指令", "甲乙" });
    const first = tokens.items[0].object;
    try std.testing.expectEqualStrings("rule", first.get("origin").?.string);
    try std.testing.expectEqualStrings("instruction", first.get("word_type").?.string);
    try std.testing.expectEqualStrings("动词", first.get("pos").?.string);
    try std.testing.expectEqualStrings("instruction", first.get("mark").?.string);
    try std.testing.expectEqualStrings("layer1.instruction", first.get("rule_refs").?.array.items[0].string);
    const hits = result.object.get("rule_hits").?.array;
    try std.testing.expectEqual(@as(usize, 1), hits.items.len);
    try std.testing.expectEqualStrings("layer1.instruction", hits.items[0].object.get("rule_id").?.string);
    try std.testing.expect(hits.items[0].object.get("stop_on_match").?.bool);
    try std.testing.expectEqual(@as(i64, 2), hits.items[0].object.get("end").?.integer);
}

test "all registered condition operators execute and record hits" {
    const input =
        \\{"text":"甲乙","profile":{"unknown_mode":"run"},"rules":{"layers":[{"layer":2,"rules":[
        \\ {"rule_id":"char","conditions":[{"op":"char_in","value":"甲"}]},
        \\ {"rule_id":"text","conditions":[{"op":"text_in","value":"甲乙"}]},
        \\ {"rule_id":"start","conditions":[{"op":"at_start"}]},
        \\ {"rule_id":"end","conditions":[{"op":"at_end","length":2}]},
        \\ {"rule_id":"range","conditions":[{"op":"match_range","range":[0,1]}]}
        \\]}]}}
    ;
    var parsed = try ju.parse(std.testing.allocator, input);
    defer parsed.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ctx = ju.Context{ .allocator = a };
    const result = try segmentCommand(&ctx, a, parsed.value);
    const hits = result.object.get("rule_hits").?.array;
    try std.testing.expectEqual(@as(usize, 5), hits.items.len);
    const expected_ids = [_][]const u8{ "char", "end", "range", "start", "text" };
    for (hits.items, expected_ids) |hit, expected_id| {
        try std.testing.expectEqual(@as(i64, 0), hit.object.get("start").?.integer);
        try std.testing.expectEqualStrings(expected_id, hit.object.get("rule_id").?.string);
    }
}

test "unknown condition and action operators are rejected before segmentation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ctx = ju.Context{ .allocator = a };
    inline for (.{ "condition", "action" }) |kind| {
        var operation = ju.Object.empty;
        try ju.put(a, &operation, "op", ju.string("arbitrary_script"));
        var rule = ju.Object.empty;
        if (std.mem.eql(u8, kind, "condition")) {
            var conditions = ju.Array.init(a);
            try conditions.append(.{ .object = operation });
            try ju.put(a, &rule, "conditions", .{ .array = conditions });
        } else {
            try ju.put(a, &rule, "actions", .{ .object = operation });
        }
        var rule_array = ju.Array.init(a);
        try rule_array.append(.{ .object = rule });
        var layer = ju.Object.empty;
        try ju.put(a, &layer, "layer", ju.integer(1));
        try ju.put(a, &layer, "rules", .{ .array = rule_array });
        var layers = ju.Array.init(a);
        try layers.append(.{ .object = layer });
        var rules = ju.Object.empty;
        try ju.put(a, &rules, "layers", .{ .array = layers });
        try std.testing.expectError(error.Api, validateRules(&ctx, a, .{ .object = rules }));
        try std.testing.expectEqualStrings("RULE_SET_INVALID", ctx.api_error.?.code);
    }
}

test "strict path backtracks from high frequency dead end" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var profile = ju.Object.empty;
    try ju.put(a, &profile, "path_failure_policy", ju.string("strict"));
    var payload = ju.Object.empty;
    try ju.put(a, &payload, "text", ju.string("abc"));
    try ju.put(a, &payload, "profile", .{ .object = profile });
    var dictionary = ju.Array.init(a);
    for ([_]struct { key: []const u8, frequency: i64 }{
        .{ .key = "ab", .frequency = 100 },
        .{ .key = "a", .frequency = 1 },
        .{ .key = "bc", .frequency = 1 },
    }) |entry| {
        var item = ju.Object.empty;
        try ju.put(a, &item, "key", ju.string(entry.key));
        try ju.put(a, &item, "frequency", ju.integer(entry.frequency));
        try dictionary.append(.{ .object = item });
    }
    try ju.put(a, &payload, "dictionary", .{ .array = dictionary });
    var ctx = ju.Context{ .allocator = a };
    const result = try segmentCommand(&ctx, a, .{ .object = payload });
    const stats = result.object.get("statistics").?.object;
    try std.testing.expect(stats.get("backtrack_count").?.integer >= 1);
    const tokens = result.object.get("tokens").?.array;
    try std.testing.expectEqual(@as(usize, 2), tokens.items.len);
    try std.testing.expectEqualStrings("a", tokens.items[0].object.get("text").?.string);
    try std.testing.expectEqualStrings("bc", tokens.items[1].object.get("text").?.string);
}

test "undefined rule layer is rejected" {
    const allocator = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var layer = ju.Object.empty;
    try ju.put(a, &layer, "layer", ju.integer(4));
    var layers = ju.Array.init(a);
    try layers.append(.{ .object = layer });
    var rules = ju.Object.empty;
    try ju.put(a, &rules, "layers", .{ .array = layers });
    var ctx = ju.Context{ .allocator = a };
    try std.testing.expectError(error.Api, validateRules(&ctx, a, .{ .object = rules }));
    try std.testing.expectEqualStrings("SPEC_REQUIRED", ctx.api_error.?.code);
}
