//! Rendezvous for a measured warm target shape on private Metal queues.
const std = @import("std");
const gpu = @import("gpu.zig");
const metal = @import("weights").metal;
extern "c" fn usleep(c_uint) c_int;
extern "c" fn fm_expert_event_create(*anyopaque) ?*anyopaque;
extern "c" fn fm_expert_event_release(*anyopaque) void;
extern "c" fn fm_expert_event_encode(*anyopaque, *anyopaque, u64, bool) c_int;

const rows = 31;
const hidden = 2048;
const width = 512;
const choices = 8;
const projected = choices * width;
const Counter = std.atomic.Value(u32);

const Packet = struct { bank: u32, up: u32, out: metal.Buffer, offset: u32, stride: u32 };
pub const Group = struct {
    lanes: u32,
    cancelled: *std.atomic.Value(bool),
    arena: metal.Buffer,
    tasks: metal.Buffer,
    pack_events: [4]?*anyopaque = @splat(null),
    done: ?*anyopaque = null,
    arrived: [4]Counter = @splat(.init(0)),
    assigned: Counter = .init(0),
    packets: [4]Packet = undefined,

    pub fn init(ctx: metal.Context, n: usize, cancelled: *std.atomic.Value(bool)) !Group {
        if (n < 2 or n > 4) return error.InvalidExpertLanes;
        const arena = try ctx.alloc(n * rows * (hidden + choices + projected));
        errdefer arena.deinit();
        const tasks = try ctx.alloc(6400);
        errdefer tasks.deinit();
        var group: Group = .{ .lanes = @intCast(n), .cancelled = cancelled, .arena = arena, .tasks = tasks };
        errdefer for (group.pack_events) |opt| {
            if (opt) |event| fm_expert_event_release(event);
        };
        for (group.pack_events[0..n]) |*event| event.* = fm_expert_event_create(ctx.handle) orelse return error.MetalEventUnavailable;
        group.done = fm_expert_event_create(ctx.handle) orelse return error.MetalEventUnavailable;
        return group;
    }

    pub fn deinit(self: *Group) void {
        for (self.pack_events) |opt| if (opt) |event| fm_expert_event_release(event);
        fm_expert_event_release(self.done.?);
        self.arena.deinit();
        self.tasks.deinit();
    }

    fn wait(self: *Group, counter: *const Counter, value: u32) !void {
        while (counter.load(.acquire) < value) {
            if (self.cancelled.load(.acquire)) return error.ExpertGroupCancelled;
            _ = usleep(20);
        }
    }
};

fn deviceEvent(ctx: metal.Context, event: *anyopaque, value: u32, signal: bool) !void {
    if (fm_expert_event_encode(ctx.handle, event, value, signal) == 0) return error.InvalidExpertEvent;
}

fn copy(ctx: metal.Context, src: metal.Buffer, x: u32, xs: u32, dst: metal.Buffer, y: u32, ys: u32, n: u32) !void {
    if ((x | xs | y | ys | n) % 4 != 0) return error.InvalidExpertAlignment;
    var p: gpu.Params = .{ .rows = rows, .x = x, .xs = xs, .y = y, .ys = ys, .n = n / 4 };
    try gpu.dispatch(ctx, "mk_capture_vec4", &.{ src, dst }, &p, @as(usize, rows) * p.n, 256);
}

pub const Endpoint = struct {
    group: *Group,
    lane: u32,
    round: u32,
    visits: u32 = 0,

    /// Each host wait follows a committed signal. Failure before publishing any signal
    /// only cancels host enrollment, so another queue cannot wait on unsubmitted work.
    pub fn project(self: *Endpoint, ctx_in: metal.Context, buffers: []const metal.Buffer, shape: gpu.ParamsX, bank: u32, up: u32) !void {
        const group = self.group;
        if (self.visits >= 39 or shape.p.row0 != 0 or shape.p.rows != rows or shape.p.n != hidden or shape.p.heads != choices or shape.p.m != width or
            shape.p.dim != 256 or shape.p.flags != 0 or buffers.len != 8) return error.UnsupportedExpertShape;
        self.visits += 1;
        const epoch = self.round * 64 + self.visits;
        const src = buffers[6];
        const total = group.lanes * rows;
        const routes = total * hidden;
        const outputs = routes + total * choices;
        const base = self.lane * rows;
        var ctx = ctx_in;
        ctx.nano_dispatch_flags = null;
        try copy(ctx, src, shape.p.x, shape.p.xs, group.arena, base * hidden, hidden, hidden);
        try copy(ctx, src, shape.p.z, shape.p.zs, group.arena, routes + base * choices, choices, choices);
        group.packets[self.lane] = .{ .bank = bank, .up = up, .out = src, .offset = shape.p.y, .stride = shape.p.ys };
        try deviceEvent(ctx, group.pack_events[self.lane].?, epoch, true);
        try gpu.flushAsync(ctx);
        group.arrived[self.lane].store(epoch, .release);

        if (self.lane == 0) {
            for (group.arrived[0..group.lanes], 0..) |*seen, i| {
                try group.wait(seen, epoch);
                const packet = group.packets[i];
                if (packet.bank != bank or packet.up != up) return error.MismatchedExpertLayer;
                if (i != 0) try deviceEvent(ctx, group.pack_events[i].?, epoch, false);
            }
            var route: gpu.Params = .{ .rows = total, .x = routes, .xs = choices, .heads = choices, .dim = 256, .pad_r = width / 4, .taps = hidden / 8, .kind = width / 32 };
            try gpu.dispatch(ctx, "mk_mlx_moe_group_routes_tasks_b4_wide", &.{ group.arena, group.tasks }, &route, 256, 256);
            var shape_pooled = shape;
            shape_pooled.p.rows = total;
            shape_pooled.p.x = 0;
            shape_pooled.p.xs = hidden;
            shape_pooled.p.y = outputs;
            shape_pooled.p.ys = projected;
            shape_pooled.p.z = routes;
            shape_pooled.p.zs = choices;
            var all = buffers[0..8].*;
            all[6] = group.arena;
            all[7] = group.tasks;
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb1_fp32_al16", &all, &shape_pooled, group.tasks, 0, 32);
            ctx.nano_dispatch_flags = gpu.d2_concurrent;
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb2_fp32_al16", &all, &shape_pooled, group.tasks, 12, 128);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_sk2_64_wb3_fp32_al16", &all, &shape_pooled, group.tasks, 24, 128);
            try gpu.dispatchIndirect(ctx, "mk_mlx_moe_gate_up_q4_wb4_regmma_fp32", &all, &shape_pooled, group.tasks, 112, 128);
            ctx.nano_dispatch_flags = null;
            for (group.packets[0..group.lanes], 0..) |packet, i| {
                const off = outputs + @as(u32, @intCast(i)) * rows * projected;
                try copy(ctx, group.arena, off, projected, packet.out, packet.offset, packet.stride, projected);
            }
            try deviceEvent(ctx, group.done.?, epoch, true);
            try gpu.flushAsync(ctx);
            group.assigned.store(epoch, .release);
        } else {
            try group.wait(&group.assigned, epoch);
            try deviceEvent(ctx, group.done.?, epoch, false);
        }
        // The existing bridge caps outstanding command buffers per queue.
        try gpu.drain(ctx, 6);
    }
};
