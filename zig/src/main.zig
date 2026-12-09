const std = @import("std");
const ju = @import("jsonutil.zig");
const commands = @import("commands.zig");

const max_input_bytes = 16 * 1024 * 1024;

const stdin_reader_buffer_size = 16 * 1024;
const stdout_writer_buffer_size = 16 * 1024;

fn writeEnvelope(io: std.Io, value: ju.Value) !void {
    var buffer: [stdout_writer_buffer_size]u8 = undefined;
    var file_writer: std.Io.File.Writer = .init(.stdout(), io, &buffer);
    const writer = &file_writer.interface;
    try std.json.Stringify.value(value, .{}, writer);
    try writer.writeByte('\n');
    try writer.flush();
}

fn errorOutput(init: std.process.Init, id: []const u8, api_error: ju.ApiError) void {
    const allocator = init.arena.allocator();
    const envelope = ju.errorEnvelope(allocator, id, api_error) catch return;
    writeEnvelope(init.io, envelope) catch {};
}

/// CLI entry: reads one JSON request from stdin, a file path, or a JSON argument.
pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const args = try init.minimal.args.toSlice(allocator);
    var input: []const u8 = undefined;
    var owned_input = false;
    if (args.len >= 2) {
        if (std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h")) {
            var buffer: [4096]u8 = undefined;
            var file_writer: std.Io.File.Writer = .init(.stdout(), init.io, &buffer);
            try file_writer.interface.writeAll("usage: zig build run -- [command.json | JSON]\nIf omitted, one JSON request is read from stdin.\n");
            try file_writer.interface.flush();
            return;
        }
        if (std.mem.startsWith(u8, args[1], "{")) {
            input = args[1];
        } else {
            input = std.Io.Dir.cwd().readFileAlloc(init.io, args[1], allocator, .limited(max_input_bytes)) catch {
                errorOutput(init, "", .{ .code = "INPUT_FILE_UNREADABLE", .message = "无法读取命令文件", .path = "/argv/1", .retryable = true });
                return;
            };
            owned_input = true;
        }
    } else {
        var buffer: [stdin_reader_buffer_size]u8 = undefined;
        var file_reader: std.Io.File.Reader = .initStreaming(.stdin(), init.io, &buffer);
        input = file_reader.interface.allocRemaining(allocator, .limited(max_input_bytes)) catch {
            errorOutput(init, "", .{ .code = "JSON_SIZE_LIMIT", .message = "stdin 读取失败或超过 16 MiB", .path = "/", .retryable = true });
            return;
        };
        owned_input = true;
    }
    defer if (owned_input) allocator.free(input);

    var ctx = ju.Context{ .allocator = allocator };
    const parsed = ju.parse(allocator, input) catch {
        errorOutput(init, "", .{ .code = "JSON_INVALID", .message = "输入不是合法 JSON，或包含重复对象键", .path = "/" });
        return;
    };
    defer parsed.deinit();

    var request_id: []const u8 = "";
    if (parsed.value == .object) {
        if (parsed.value.object.get("id")) |id| {
            if (id == .string) request_id = id.string;
        }
    }
    const envelope = commands.handleRequest(&ctx, allocator, parsed.value) catch |err| switch (err) {
        error.Api => try ju.errorEnvelope(allocator, request_id, ctx.api_error.?),
        error.OutOfMemory => {
            errorOutput(init, request_id, .{ .code = "OUT_OF_MEMORY", .message = "内存分配失败", .path = "/", .retryable = true });
            return;
        },
        else => {
            errorOutput(init, request_id, .{ .code = "INTERNAL_ERROR", .message = "命令执行失败", .path = "/", .retryable = false });
            return;
        },
    };
    try writeEnvelope(init.io, envelope);
}

test {
    _ = @import("jsonutil.zig");
    _ = @import("text.zig");
    _ = @import("frequency.zig");
    _ = @import("segment.zig");
    _ = @import("spacetime.zig");
    _ = @import("prompt.zig");
    _ = @import("test_runner.zig");
    _ = @import("commands.zig");
}
