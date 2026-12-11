//! Research-only text-session service. The parent passes connected Unix sockets.
const std = @import("std");
const df = @import("dflash2.zig");
const exec = @import("exec.zig");
const gpu = @import("gpu.zig");
const io = @import("io.zig");
const metal = @import("weights").metal;
const Cache = @import("prompt_prefix.zig").Cache;
const session = @import("session.zig");
const allocator = std.heap.c_allocator;

extern "c" fn fm_http_prefix_lock() void;
extern "c" fn fm_http_prefix_unlock() void;
extern "c" fn fm_http_peer_closed(c_int) bool;
extern "c" fn fm_model_allocated(*anyopaque) u64;
extern "c" fn fm_model_admission_limit(*anyopaque) u64;
extern "c" fn fm_prefix_pressure() c_int;
extern "c" fn shutdown(c_int, c_int) c_int;

pub const Shared = struct {
    root: *exec.Engine,
    draft: *df.Draft,
    cache: Cache = .{},
};

pub threadlocal var shared: ?*Shared = null;
pub threadlocal var index: ?u8 = null;

pub fn lock() void {
    if (shared != null) fm_http_prefix_lock();
}

pub fn unlock() void {
    if (shared != null) fm_http_prefix_unlock();
}

pub fn disconnected() bool {
    return io.channel >= 0 and fm_http_peer_closed(io.channel);
}

const Restore = struct {
    position: usize,
    reused: usize,
    dispatches: u64 = 0,
    forwards: usize = 0,
    disk_tokens: usize = 0,
};

/// A miss is computed once on the ordinary full-width engine. The cache copies
/// its immutable checkpoints into each lane's private target and draft buffers.
pub fn restore(group: *Shared, engine: *exec.Engine, draft: *df.Draft, ids: []const u32, scope: []const u8, boundary: usize) !Restore {
    lock();
    defer unlock();
    const cache = &group.cache;
    const grid = group.root.batch;
    const first = Cache.firstBlock(grid);
    const hit = try cache.restoreWithGrid(engine, draft, ids, scope, grid, first, boundary);
    var result: Restore = .{ .position = hit.count, .reused = hit.count, .disk_tokens = cache.last_disk_tokens };
    if (Cache.blockLength(hit.count, grid, first, boundary) > ids.len - hit.count) return result;

    group.root.reset();
    group.draft.reset();
    const base = try cache.restoreWithGrid(group.root, group.draft, ids, scope, grid, first, boundary);
    var parent = base.node;
    var cursor = base.count;
    while (cursor < ids.len) {
        const size = Cache.blockLength(cursor, grid, first, boundary);
        if (size > ids.len - cursor) break;
        const block = ids[cursor..][0..size];
        const stats = try group.draft.prefillCheckpoint(group.root, block);
        result.dispatches += stats.dispatches;
        result.forwards += stats.forwards;
        parent = cache.insert(allocator, group.root, group.draft, block, scope, parent) catch |err| switch (err) {
            error.OutOfMemory => null,
            else => return err,
        };
        if (parent == null) break;
        cursor += size;
    }
    // Admission may decline a checkpoint. The ordinary lane prefill consumes
    // every remaining token, even if another entry was evicted on insertion.
    engine.reset();
    draft.reset();
    const restored = try cache.restoreWithGrid(engine, draft, ids, scope, grid, first, boundary);
    result.position = restored.count;
    result.reused = @min(result.reused, restored.count);
    return result;
}

const Lane = struct {
    context: metal.Context,
    engine: exec.Engine,
    draft: *df.Draft,
    owner: *Shared,
    fd: c_int,
    number: u8,

    fn init(self: *Lane, owner: *Shared, target: []const u8, draft_dir: []const u8, fd: c_int, number: u8) !void {
        const handle = owner.root.ctx.handle;
        const used = fm_model_allocated(handle);
        const limit = fm_model_admission_limit(handle);
        if (fm_prefix_pressure() >= 2 or limit <= used or limit - used < (2 << 30)) return error.InsufficientMetalHeadroom;
        self.context = try gpu.openQwen4M2Max(allocator, target, draft_dir);
        errdefer self.context.deinit();
        self.engine = try owner.root.isolatedSibling(allocator, self.context);
        errdefer self.engine.deinit();
        var source = owner.draft.*;
        source.gpa = allocator;
        self.draft = try source.sibling(&self.engine);
        errdefer self.draft.deinit();
        if (self.engine.arena.handle == owner.root.arena.handle or self.draft.fc.buffer.handle != source.fc.buffer.handle)
            return error.InvalidPrivateLane;
        for (self.engine.bound, owner.root.bound) |child, weight| {
            if (child.buffer.handle != weight.buffer.handle) return error.DuplicatedWeight;
        }
        self.owner = owner;
        self.fd = fd;
        self.number = number;
    }

    fn deinit(self: *Lane) void {
        self.draft.deinit();
        self.engine.deinit();
        self.context.deinit();
    }

    fn serve(self: *Lane) void {
        shared = self.owner;
        index = self.number;
        io.channel = self.fd;
        defer _ = shutdown(self.fd, 2);
        session.runWithDraft(&self.engine, allocator, self.draft) catch |err| {
            std.debug.print("HTTP lane {d} stopped: {s}\n", .{ self.number, @errorName(err) });
        };
    }
};

pub fn run(root: *exec.Engine, draft: *df.Draft, target: []const u8, draft_dir: []const u8, descriptors: []const u8) !void {
    var fds: [4]c_int = undefined;
    var items = std.mem.splitScalar(u8, descriptors, ',');
    for (&fds, 0..) |*fd, i| {
        fd.* = try std.fmt.parseInt(c_int, items.next() orelse return error.InvalidLaneDescriptors, 10);
        if (fd.* <= 2 or std.mem.indexOfScalar(c_int, fds[0..i], fd.*) != null) return error.InvalidLaneDescriptors;
    }
    if (items.next() != null) return error.InvalidLaneDescriptors;
    var owner: Shared = .{ .root = root, .draft = draft };
    owner.cache.initialize(fm_model_admission_limit(root.ctx.handle));
    defer owner.cache.deinit();
    var lanes: [4]Lane = undefined;
    var ready: usize = 0;
    defer for (lanes[0..ready]) |*lane| lane.deinit();
    for (&lanes, fds, 0..) |*lane, fd, i| {
        try lane.init(&owner, target, draft_dir, fd, @intCast(i));
        ready += 1;
    }
    var threads: [4]?std.Thread = @splat(null);
    defer for (threads) |thread| if (thread) |t| t.join();
    errdefer for (fds) |fd| { _ = shutdown(fd, 2); };
    for (&threads, &lanes) |*thread, *lane| thread.* = try std.Thread.spawn(.{}, Lane.serve, .{lane});
}
