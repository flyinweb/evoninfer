//! Join only private lanes that arrived while an identical cacheable prefix was restoring.
const std = @import("std");
const df = @import("dflash2.zig");
const exec = @import("exec.zig");
const gpu = @import("gpu.zig");
const io = @import("io.zig");
const queues = @import("evon_http_queues.zig");
const Cache = @import("prompt_prefix.zig").Cache;
const metal = @import("weights").metal;

extern "c" fn fm_ready_prefix_lock() void;
extern "c" fn fm_ready_prefix_unlock() void;
extern "c" fn fm_ready_prefix_wait() void;
extern "c" fn fm_ready_prefix_notify() void;
extern "c" fn fm_ready_prefix_barrier(*anyopaque) void;
extern "c" fn fm_qwen4_m2max_misses(*anyopaque) u32;

pub const Result = struct {
    restored: queues.Restore,
    prefill: df.PrefillResult,
    id: u64 = 0,
    lanes: usize = 1,
    submissions: u64 = 0,
    rows: usize = 0,
    arrived: f64, prefix_ready: f64, encode_start: f64, complete: f64,
    archive_misses: u32 = 0,
};

const Job = struct {
    lane: usize, owner: *queues.Shared, engine: *exec.Engine, draft: *df.Draft,
    ids: []const u32, scope: []const u8, cutoff: usize, boundary: usize, prefix: usize,
    arrived: f64,
    peers: [4]?*Job = @splat(null),
    result: Result = undefined,
    failure: ?anyerror = null,
    done: bool = false,

    fn matches(self: *const Job, other: *const Job) bool {
        return self.owner == other.owner and self.prefix == other.prefix and
            self.boundary == other.boundary and std.mem.eql(u8, self.scope, other.scope) and
            std.mem.eql(u32, self.ids[0..self.prefix], other.ids[0..other.prefix]);
    }

    fn restore(self: *Job) !void {
        self.result.restored = try queues.restore(self.owner, self.engine, self.draft,
            self.ids[0..self.cutoff], self.scope, self.boundary);
    }

    fn suffix(self: *const Job) []const u32 {
        return self.ids[self.result.restored.position..];
    }

    fn encode(self: *Job, context: metal.Context) !void {
        const original = self.engine.ctx;
        self.engine.ctx = context;
        self.engine.ready_prefix_encode = true;
        defer {
            self.engine.ctx = original;
            self.engine.ready_prefix_encode = false;
        }
        self.result.prefill = try self.draft.prefill(self.engine, self.suffix());
    }
};

// A native owner has four fixed lanes, each executing at most one request at a time.
var leaders: [4]?*Job = @splat(null);
var sequence: u64 = 0;

fn prepare(leader: *Job) !void {
    // The leader starts root construction immediately, leaving the registration lock free.
    const root = leader.restore();
    fm_ready_prefix_lock();
    leaders[leader.lane] = null;
    sequence += 1;
    const group_id = sequence;
    fm_ready_prefix_unlock();
    try root;
    const prefix_ready = try io.now();

    var jobs: [4]*Job = undefined;
    var count: usize = 1;
    jobs[0] = leader;
    var eligible = leader.result.restored.position == leader.prefix;
    for (leader.peers) |item| if (item) |other| {
        try other.restore();
        eligible = eligible and other.result.restored.position == other.prefix;
        jobs[count] = other;
        count += 1;
    };
    const encode_start = try io.now();
    for (jobs[0..count]) |job| {
        job.result.arrived = job.arrived;
        job.result.prefix_ready = prefix_ready;
        job.result.encode_start = encode_start;
        job.result.rows = job.suffix().len;
        job.result.id = group_id;
        job.result.lanes = 1;
        job.result.submissions = 0;
        job.result.archive_misses = 0;
    }
    if (count == 1 or !eligible) {
        for (jobs[0..count]) |job| {
            job.result.prefill = try job.draft.prefill(job.engine, job.suffix());
            job.result.complete = try io.now();
        }
        return;
    }

    const context = leader.engine.ctx;
    const before = context.stats();
    const misses = fm_qwen4_m2max_misses(context.handle);
    // On error settle command references before returning private engines to their lanes.
    errdefer context.finish() catch {};
    for (jobs[0..count]) |job| {
        try job.encode(context);
        fm_ready_prefix_barrier(context.handle);
    }
    try gpu.finishWait(context, false, null);
    const complete = try io.now();
    const submitted = context.stats().submissions - before.submissions;
    for (jobs[0..count]) |job| {
        job.result.complete = complete;
        job.result.lanes = count;
        job.result.submissions = submitted;
        job.result.archive_misses = fm_qwen4_m2max_misses(context.handle) - misses;
    }
}

pub fn prefill(owner: *queues.Shared, engine: *exec.Engine, draft: *df.Draft, ids: []const u32, scope: []const u8, cutoff: usize, boundary: usize) !?Result {
    const enabled = std.c.getenv("EVON_READY_PREFIX") orelse return null;
    if (!std.mem.eql(u8, std.mem.span(enabled), "1")) return null;
    const grid = owner.root.batch;
    const first = Cache.firstBlock(grid);
    var prefix: usize = 0;
    while (prefix < cutoff) {
        const rows = Cache.blockLength(prefix, grid, first, boundary);
        if (rows > cutoff - prefix) break;
        prefix += rows;
    }
    if (prefix == 0 or ids.len - prefix < 17 or ids.len - prefix > 32) return null;
    var job: Job = .{ .lane = queues.index orelse return null, .owner = owner, .engine = engine,
        .draft = draft, .ids = ids, .scope = scope, .cutoff = cutoff, .boundary = boundary, .prefix = prefix, .arrived = try io.now() };
    fm_ready_prefix_lock();
    for (leaders) |current| if (current) |leader| {
        if (leader.matches(&job)) {
            leader.peers[job.lane] = &job;
            while (!job.done) fm_ready_prefix_wait();
            fm_ready_prefix_unlock();
            if (job.failure) |failure| return failure;
            return job.result;
        }
    };
    leaders[job.lane] = &job;
    fm_ready_prefix_unlock();

    const outcome = prepare(&job);
    fm_ready_prefix_lock();
    defer fm_ready_prefix_unlock();
    const failure: ?anyerror = if (outcome) |_| null else |err| err;
    if (failure != null) job.engine.failed = true;
    for (job.peers) |item| if (item) |peer| {
        if (failure != null) peer.engine.failed = true;
        peer.failure = failure;
        peer.done = true;
    };
    fm_ready_prefix_notify();
    try outcome;
    return job.result;
}
