// Exercise independent Metal command queues while keeping one immutable model owner.
const std = @import("std");
const metal = @import("weights").metal;
const gpu = @import("gpu.zig");
const exec = @import("exec.zig");
const df = @import("dflash2.zig");
const kv = @import("kv_cartridge.zig");
const io = @import("io.zig");
const loader = @import("loader.zig");
extern "c" fn usleep(c_uint) c_int;
extern "c" fn fm_model_allocated(*anyopaque) u64;
extern "c" fn fm_model_admission_limit(*anyopaque) u64;
extern "c" fn fm_prefix_pressure() c_int;
extern "c" fn fm_qwen4_m2max_hits(*anyopaque) u32;
extern "c" fn fm_qwen4_m2max_misses(*anyopaque) u32;
extern "c" fn fm_qwen4_m2max_literals(*anyopaque) bool;

const allocator = std.heap.c_allocator;
const Counter = std.atomic.Value(u32);
const ToolTurn = struct { tokens: []const u32, hint_ids: []const u32, hint_width: u32, hint_after_start: bool, limit: u32 };
const ToolJob = struct { turns: [2]ToolTurn, first_call: []const u8 };
const Input = struct { tokens: []const u32, follow: u32, job: ?ToolJob = null };
const Config = struct { lanes: []const Input, checkpoint: []const u8, scratch: []const u8, parallel: []const bool };
const Hex = [64]u8;
const Snapshot = struct { scores: Hex, selected: u32, target: Hex, draft: Hex, position: u32 };
const TurnResult = struct { tokens: Hex, count: usize, eos: bool, prefill_s: f64, decode_s: f64, batches: usize, hint_accepted: usize, dispatches: u64 };
const JobResult = struct { turns: [2]?TurnResult = .{ null, null } };
const Observation = struct { job: ?JobResult = null, gpu_seconds: f64, start: f64, end: f64, dispatches: u64, hits: u32, misses: u32, initial: Snapshot, following: Snapshot };
const Shared = struct {
    primary: *exec.Engine,
    source: *df.Draft,
    target_dir: []const u8,
    draft_dir: []const u8,
    config: Config,
    cancel: std.atomic.Value(bool) = .init(false),
    restore: Counter = .init(0),
    audit: Counter = .init(0),
};

fn wait(counter: *const Counter, epoch: u32, group: *const Shared) !void {
    while (counter.load(.acquire) < epoch) {
        if (group.cancel.load(.acquire)) return error.LaneCancelled;
        _ = usleep(100);
    }
}

fn hash(bytes: []const u8) Hex {
    var binary: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &binary, .{});
    const digits = "0123456789abcdef";
    var result: Hex = undefined;
    for (binary, 0..) |byte, i| {
        result[2 * i] = digits[byte >> 4];
        result[2 * i + 1] = digits[byte & 15];
    }
    return result;
}

fn fileHash(a: std.mem.Allocator, path: []const u8) !Hex {
    const view = try metal.Mapping.open(a, path);
    defer view.deinit();
    return hash(view.bytes);
}

fn snapshot(engine: *exec.Engine, draft: *df.Draft, a: std.mem.Allocator, row: u32, path: []const u8, draft_path: []const u8) !Snapshot {
    const scores = try engine.logits(row);
    if (scores.len != 248320) return error.InvalidVocabulary;
    for (scores) |value| if (!std.math.isFinite(value)) return error.NonFiniteScore;
    const score_hash = hash(std.mem.sliceAsBytes(scores));
    const selected = try engine.next(row);
    _ = try kv.save(engine, a, path, .f32, "{}");
    try draft.saveCartridge(a, draft_path);
    return .{ .scores = score_hash, .selected = selected, .target = try fileHash(a, path), .draft = try fileHash(a, draft_path), .position = engine.position };
}

/// Run the actual greedy Qwen+DFlash2 transaction. Submit the supplied tool observation
/// only when the model emitted the exact call that generated it. Both durations include
/// native completion, while cartridge serialization and full-score hashing are outside.
fn toolJob(engine: *exec.Engine, draft: *df.Draft, job: ToolJob, row: *u32, out: *JobResult) !u64 {
    var total_dispatches: u64 = 0;
    var generated: [256]u32 = undefined;
    for (job.turns, 0..) |turn, index| {
        if (turn.limit == 0 or turn.limit > generated.len or turn.tokens.len > 64 or turn.tokens.len == 0 or turn.hint_width == 0 or turn.hint_width > 32)
            return error.InvalidToolFrame;
        const start = try io.now();
        const pf = try draft.prefill(engine, turn.tokens);
        const scores = try engine.logits(pf.last_row);
        for (scores) |v| if (!std.math.isFinite(v)) return error.NonFiniteScore;
        const first = try engine.next(pf.last_row);
        const middle = try io.now();
        const gen = try draft.decodeGreedy(engine, first, generated[0..turn.limit], .{
            .commit_all = true,
            .stop_on_eos = true,
            .hint_ids = turn.hint_ids,
            .hint_width = turn.hint_width,
            .hint_after_start = turn.hint_after_start,
        });
        const end = try io.now();
        const signature = hash(std.mem.sliceAsBytes(generated[0..gen.count]));
        out.turns[index] = .{ .tokens = signature, .count = gen.count, .eos = gen.eos, .prefill_s = middle - start, .decode_s = end - middle, .batches = gen.batches, .hint_accepted = gen.hint_accepted, .dispatches = pf.dispatches + gen.dispatches };
        row.* = gen.last_row;
        total_dispatches += pf.dispatches + gen.dispatches;
        if (index == 0 and !std.mem.eql(u8, &signature, job.first_call)) break;
    }
    return total_dispatches;
}

const Lane = struct {
    lane: usize,
    group: *Shared,
    ready: Counter = .init(0),
    grant: Counter = .init(0),
    done: Counter = .init(0),
    audited: Counter = .init(0),
    initialized: Counter = .init(0),
    resources: std.ArrayList(usize) = .empty,
    immutable_weights: usize = 0,
    phase: []const u8 = "admission",
    result: Observation = undefined,

    fn record(self: *Lane, buffer: metal.Buffer) !void {
        try self.resources.append(allocator, @intFromPtr(buffer.handle));
    }

    fn run(self: *Lane) !void {
        const shared = self.group;
        const cfg = shared.config;
        const input = cfg.lanes[self.lane];
        const ctx = try gpu.openQwen4M2Max(allocator, shared.target_dir, shared.draft_dir);
        defer ctx.deinit();
        var engine = try shared.primary.isolatedSibling(allocator, ctx);
        defer engine.deinit();
        var source = shared.source.*;
        source.gpa = allocator;
        const draft = try source.sibling(&engine);
        defer draft.deinit();
        if (engine.arena.handle == shared.primary.arena.handle or !fm_qwen4_m2max_literals(ctx.handle) or draft.fc.buffer.handle != source.fc.buffer.handle or draft.rope_tables.handle != source.rope_tables.handle)
            return error.WrongWeightOrArena;
        for (engine.bound, shared.primary.bound) |child, parent| {
            if (child.buffer.handle != parent.buffer.handle) return error.DuplicatedWeight;
            if (child.quant) |q| {
                const original = parent.quant orelse return error.DuplicatedWeight;
                if (q.scales.handle != original.scales.handle or q.biases.handle != original.biases.handle)
                    return error.DuplicatedWeight;
            }
        }
        self.immutable_weights = engine.bound.len;
        try self.record(engine.arena);
        for (engine.caches, shared.primary.caches) |child, parent| if (child) |buffer| {
            if (parent != null and parent.?.handle == buffer.handle) return error.SharedWritableCache;
            try self.record(buffer);
        };
        inline for (.{ "capture_buf", "arena", "top_part_vals", "top_part_ids", "top_vals", "top_ids", "out_tokens", "pipe_state", "splitk_buf", "att_partials" }) |field| {
            const buffer = @field(draft, field);
            if (buffer.handle == @field(source, field).handle) return error.SharedWritableDraft;
            try self.record(buffer);
        }
        for (draft.k_rings, source.k_rings, draft.v_rings, source.v_rings) |k, pk, v, pv| {
            if (k.handle == pk.handle or v.handle == pv.handle) return error.SharedWritableDraft;
            try self.record(k);
            try self.record(v);
        }
        self.initialized.store(1, .release);
        const original_draft = try std.fmt.allocPrint(allocator, "{s}.df2", .{cfg.checkpoint});
        defer allocator.free(original_draft);
        for (cfg.parallel, 1..) |_, round| {
            const epoch: u32 = @intCast(round);
            try wait(&shared.restore, epoch, shared);
            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            const a = arena.allocator();
            self.phase = "restore";
            _ = try kv.load(&engine, a, cfg.checkpoint);
            try draft.loadCartridge(a, original_draft, engine.position);
            if (engine.position != 3237) return error.WrongCheckpoint;
            const path = try std.fmt.allocPrint(a, "{s}/lane-{d}.kv", .{ cfg.scratch, self.lane });
            const draft_path = try std.fmt.allocPrint(a, "{s}.df2", .{path});
            self.ready.store(epoch, .release);
            try wait(&self.grant, epoch, shared);
            self.phase = "prefill";
            var row: u32 = 0;
            const before = ctx.stats();
            self.result.job = null;
            self.result.start = try io.now();
            if (input.job) |request| {
                self.result.job = .{};
                self.result.dispatches = try toolJob(&engine, draft, request, &row, &self.result.job.?);
            } else {
                const forward = try draft.prefill(&engine, input.tokens);
                self.result.dispatches = forward.dispatches;
                row = forward.last_row;
            }
            self.result.end = try io.now();
            self.result.gpu_seconds = ctx.stats().gpu_seconds - before.gpu_seconds;
            self.result.hits = fm_qwen4_m2max_hits(ctx.handle);
            self.result.misses = fm_qwen4_m2max_misses(ctx.handle);
            self.done.store(epoch, .release);
            try wait(&shared.audit, epoch, shared);
            self.phase = "initial-state";
            self.result.initial = try snapshot(&engine, draft, a, row, path, draft_path);
            self.phase = "following";
            const follow = try draft.prefill(&engine, &.{if (input.job != null) self.result.initial.selected else input.follow});
            self.result.following = try snapshot(&engine, draft, a, follow.last_row, path, draft_path);
            self.audited.store(epoch, .release);
        }
    }

    fn thread(self: *Lane) void {
        self.run() catch |err| {
            std.debug.print("Isolated lane {d}: {s} at {s}\n", .{ self.lane, @errorName(err), self.phase });
            self.group.cancel.store(true, .release);
        };
    }
};

fn emit(value: anytype) !void {
    const bytes = try std.json.Stringify.valueAlloc(allocator, value, .{});
    defer allocator.free(bytes);
    try io.out(bytes);
    try io.out("\n");
}

pub fn run(primary: *exec.Engine, draft: *df.Draft, target: []const u8, draft_dir: []const u8, path: []const u8) !void {
    const raw = try loader.readFile(allocator, path);
    defer allocator.free(raw);
    const parsed = try std.json.parseFromSlice(Config, allocator, raw, .{});
    defer parsed.deinit();
    const cfg = parsed.value;
    if (cfg.lanes.len < 2 or cfg.lanes.len > 4 or cfg.parallel.len == 0 or cfg.parallel.len > 12)
        return error.InvalidLaneCount;
    for (cfg.lanes) |lane| if (lane.tokens.len < 29 or lane.tokens.len > 34) return error.InvalidLaneInput;
    var group: Shared = .{ .primary = primary, .source = draft, .config = cfg, .target_dir = target, .draft_dir = draft_dir };
    var storage: [4]Lane = undefined;
    const lanes = storage[0..cfg.lanes.len];
    var threads: [4]?std.Thread = @splat(null);
    var created: usize = 0;
    defer {
        group.cancel.store(true, .release);
        for (threads) |t| if (t) |thread| thread.join();
        for (lanes[0..created]) |*lane| lane.resources.deinit(allocator);
    }
    const before = fm_model_allocated(primary.ctx.handle);
    try emit(.{ .event = "owner", .allocated = before, .limit = fm_model_admission_limit(primary.ctx.handle) });
    for (lanes, 0..) |*lane, i| {
        const allocated = fm_model_allocated(primary.ctx.handle);
        const limit = fm_model_admission_limit(primary.ctx.handle);
        if (fm_prefix_pressure() >= 2 or limit <= allocated or limit - allocated < (2 << 30)) return error.InsufficientMetalHeadroom;
        lane.* = .{ .lane = i, .group = &group };
        created += 1;
        threads[i] = try std.Thread.spawn(.{}, Lane.thread, .{lane});
        try wait(&lane.initialized, 1, &group);
        for (lanes[0..i]) |*prev| for (prev.resources.items) |old| {
            if (std.mem.indexOfScalar(usize, lane.resources.items, old) != null) return error.SharedWritableLane;
        };
        try emit(.{ .event = "lane", .slot = i, .allocated = fm_model_allocated(primary.ctx.handle), .buffer_count = lane.resources.items.len, .weight_views = lane.immutable_weights });
    }
    for (cfg.parallel, 1..) |parallel, round| {
        const epoch: u32 = @intCast(round);
        group.restore.store(epoch, .release);
        for (lanes) |*lane| try wait(&lane.ready, epoch, &group);
        for (lanes) |*lane| {
            lane.grant.store(epoch, .release);
            if (!parallel) try wait(&lane.done, epoch, &group);
        }
        for (lanes) |*lane| try wait(&lane.done, epoch, &group);
        group.audit.store(epoch, .release);
        for (lanes) |*lane| {
            try wait(&lane.audited, epoch, &group);
            try emit(.{ .event = "observation", .round = round, .parallel = parallel, .lane = lane.lane, .result = lane.result });
        }
    }
}
