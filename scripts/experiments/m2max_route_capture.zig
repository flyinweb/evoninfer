//! A process-local probe for one registered target forward on the reference Mac.
const std = @import("std");
const metal = @import("weights").metal;
const gpu = @import("gpu.zig");
const io = @import("io.zig");

const layers = 40;
const rows = 31;
const hidden = 2048;
const top_k = 8;
const intermediate = 512;
const inputs = layers * rows * top_k;
const outputs = inputs + rows * hidden;

pub const Capture = struct {
    buffer: metal.Buffer,
    visited: usize = 0,
    geometry: [layers]struct { row0: u32, rows: u32, wide: bool } = undefined,

    pub fn init(ctx: metal.Context) !Capture {
        const buf = try ctx.alloc(outputs + rows * top_k * intermediate);
        @memset(buf.structs(u32), 0xffffffff);
        return .{ .buffer = buf };
    }

    fn copy(self: *Capture, engine: anytype, view: anytype, at: u32, width: u32, row0: u32, count: u32) !void {
        if ((view.off | view.stride | at | width) % 4 != 0) return error.UnalignedCapture;
        const vectors = width / 4;
        var params: gpu.Params = .{ .rows = count, .row0 = row0, .pos = row0, .x = view.off, .xs = view.stride, .y = at, .ys = width, .n = vectors };
        engine.ctx.nano_dispatch_flags = null;
        try gpu.dispatch(engine.ctx, "mk_capture_vec4", &.{ engine.arena, self.buffer }, &params, @as(usize, count) * vectors, 256);
        engine.force_barrier = true;
    }

    pub fn before(self: *Capture, engine: anytype, op: anytype, x: anytype, routes: anytype, row0: u32, count: u32, wide: bool) !void {
        if (self.visited >= layers or row0 + count > rows or op.experts != 256 or op.top_k != top_k or
            op.x.width != hidden or op.out.width != top_k * intermediate) return error.UnexpectedRoutedLayer;
        self.geometry[self.visited] = .{ .row0 = row0, .rows = count, .wide = wide };
        try self.copy(engine, routes, @intCast(self.visited * rows * top_k), top_k, row0, count);
        if (self.visited == 0) try self.copy(engine, x, inputs, hidden, row0, count);
        self.visited += 1;
    }

    pub fn after(self: *Capture, engine: anytype, out: anytype, row0: u32, count: u32) !void {
        if (self.visited == 1) try self.copy(engine, out, outputs, top_k * intermediate, row0, count);
    }

    pub fn write(self: *Capture, allocator: std.mem.Allocator, path: []const u8) !void {
        if (self.visited != layers) return error.IncompleteRoutedForward;
        try io.writeFile(allocator, path, std.mem.sliceAsBytes(self.buffer.floats()));
        const header = try std.json.Stringify.valueAlloc(allocator, self.geometry, .{});
        try io.writeFile(allocator, try std.fmt.allocPrint(allocator, "{s}.json", .{path}), header);
    }
};
