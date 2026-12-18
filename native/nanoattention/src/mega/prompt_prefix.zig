//! Block-hashed, tenant-scoped checkpoints for hybrid recurrent/attention models.
const std = @import("std");
const exec = @import("exec.zig");
const dflash2 = @import("dflash2.zig");
const gpu = @import("gpu.zig");
const ir = @import("ir.zig");
const Allocator = std.mem.Allocator;
const Hasher = std.crypto.hash.sha2.Sha256;
const Digest = [Hasher.digest_length]u8;
pub const linked = @hasDecl(@import("root"), "inferd_core_linked") and @import("root").inferd_core_linked;
extern "c" fn nano_admission_new(usize) ?*anyopaque;
extern "c" fn nano_admission_free(?*anyopaque) void;
extern "c" fn nano_admission_release(?*anyopaque) void;
extern "c" fn nano_admission_weighted(*anyopaque, usize) ?*anyopaque;
extern "c" fn fm_prefix_pressure() c_int;
extern "c" fn fm_prefix_spill([*]const u8, usize, usize, *Digest, *Digest) c_int;
extern "c" fn fm_prefix_submit(c_int, [*]u8, usize, *const Digest) ?*anyopaque;
extern "c" fn fm_prefix_finish(*anyopaque) c_int;
extern "c" fn fm_prefix_close(c_int) void;
extern "c" fn nano_slot_fits(u64, u64, u64) bool;
extern "c" fn fm_model_allocated(*anyopaque) u64;
extern "c" fn fm_model_admission_limit(*anyopaque) u64;

/// Sequence rows are absolute. A ring only needs the history a future reader can see.
/// Keep its physical slot offset so restoring a wrapped ring preserves addressing.
pub const Span = struct {
    start: usize,
    first: usize,
    second: usize = 0,

    pub fn pack(self: Span, dest: []f32, src: []const f32) void {
        @memcpy(dest[0..self.first], src[self.start..][0..self.first]);
        @memcpy(dest[self.first..], src[0..self.second]);
    }

    pub fn unpack(self: Span, dest: []f32, src: []const f32) void {
        @memcpy(dest[self.start..][0..self.first], src[0..self.first]);
        @memcpy(dest[0..self.second], src[self.first..]);
    }
};

pub fn stateSpan(state: ir.State, capacity: usize, words: usize, base: usize, position: usize) Span {
    if (state.pool_group != 0) {
        const tail = position % state.pool_group;
        return .{ .start = (position - tail) * state.width, .first = tail * state.width };
    }
    if (state.kind == .sequence) {
        const start = @min(words, base / state.tokens_per_row * state.width);
        const end = @min(words, position / state.tokens_per_row * state.width);
        return .{ .start = start, .first = end - start };
    }
    if (state.kind != .ring) return .{ .start = 0, .first = words };
    const rows = @min(position, state.horizon, capacity);
    if (rows == 0) return .{ .start = 0, .first = 0 };
    const start = (position - rows) % capacity;
    const first = @min(rows, capacity - start);
    return .{ .start = start * state.width, .first = first * state.width, .second = (rows - first) * state.width };
}

test "prefix ring snapshot restores only live slots across wrap" {
    const state: ir.State = .{ .name = "conv", .kind = .ring, .width = 2, .horizon = 3 };
    const span = stateSpan(state, 5, 10, 0, 7);
    const source = [_]f32{ 5, 5, 6, 6, 2, 2, 3, 3, 4, 4 };
    var packed_words: [6]f32 = undefined;
    span.pack(&packed_words, &source);
    try std.testing.expectEqualSlices(f32, &.{ 4, 4, 5, 5, 6, 6 }, &packed_words);
    var restored: [10]f32 = @splat(-1);
    span.unpack(&restored, &packed_words);
    try std.testing.expectEqualSlices(f32, &.{ 5, 5, 6, 6, -1, -1, -1, -1, 4, 4 }, &restored);
    try std.testing.expectEqual(@as(usize, 2), stateSpan(state, 5, 10, 0, 1).first);
    try std.testing.expectEqual(@as(usize, 0), stateSpan(state, 5, 10, 0, 0).first);
}

test "prefix snapshots store delta pages, compressed blocks and only unpooled raw keys" {
    const kv: ir.State = .{ .name = "key", .kind = .sequence, .width = 4 };
    var pooled = kv;
    pooled.tokens_per_row = 4;
    var raw = kv;
    raw.pool_group = 4;
    try std.testing.expectEqual(Span{ .start = 32, .first = 32 }, stateSpan(kv, 32, 128, 8, 16));
    try std.testing.expectEqual(Span{ .start = 8, .first = 8 }, stateSpan(pooled, 32, 128, 8, 16));
    try std.testing.expectEqual(@as(usize, 0), stateSpan(raw, 32, 128, 8, 16).first);
    try std.testing.expectEqual(Span{ .start = 64, .first = 12 }, stateSpan(raw, 32, 128, 8, 19));
}

fn sizeWords(eng: *const exec.Engine, draft: *const dflash2.Draft, base: usize, count: usize) usize {
    var total: usize = 0;
    for (eng.program.states, eng.caches) |state, optional| if (optional) |buf| {
        const span = stateSpan(state, buf.floats().len / state.width, buf.floats().len, base, count);
        total += span.first + span.second;
    };
    for (draft.k_rings, draft.v_rings) |k, v| total += (k.len + v.len) / @sizeOf(f32);
    return total;
}

const Snapshot = struct {
    storage: std.heap.ArenaAllocator,
    payload: []f32,
    ids: []const u32,
    scope: []const u8,
    // Lengths outlive hot buffers. The same layout addresses resident and staged disk data.
    states: []const usize,
    keys: []const usize,
    values: []const usize,
    words: usize = 0,
    sequence_words: usize = 0,
    fd: c_int = -1,
    checksum: Digest = undefined,
    sequence_checksum: Digest = undefined,
    bytes: usize,
    recent: u64,
    parent: ?usize,
    base: usize,
    digest: Digest,
    children: usize = 0,
    reused: bool = false,
    permit: ?*anyopaque = null,

    fn deinit(self: *Snapshot) void {
        if (self.fd >= 0) fm_prefix_close(self.fd);
        self.storage.child_allocator.free(self.payload);
        self.storage.deinit();
        if (linked) nano_admission_release(self.permit);
    }

    fn capture(a: Allocator, eng: *exec.Engine, draft: *dflash2.Draft, ids: []const u32, scope: []const u8, recent: u64, base: usize, parent: ?usize, digest: Digest) !Snapshot {
        var storage = std.heap.ArenaAllocator.init(a);
        errdefer storage.deinit();
        const mem = storage.allocator();
        try eng.d2Settle();
        try eng.flushGdnTape();
        if (gpu.pending(eng.ctx) != 0) try gpu.drain(eng.ctx, 0);
        const end = base + ids.len;
        if (eng.position != end or draft.ctx_pos != end) return error.InvalidPrefixPosition;
        const states = try mem.alloc(usize, eng.caches.len);
        const payload = try a.alloc(f32, sizeWords(eng, draft, base, end));
        errdefer a.free(payload);
        var sequence_words: usize = 0;
        for (eng.program.states, eng.caches, states) |state, maybe_buf, *words| {
            words.* = 0;
            const buf = maybe_buf orelse continue;
            const span = stateSpan(state, buf.floats().len / state.width, buf.floats().len, base, end);
            words.* = span.first + span.second;
            if (state.kind == .sequence and state.pool_group == 0) sequence_words += words.*;
        }
        var sequence_offset: usize = 0;
        var offset = sequence_words;
        for (eng.program.states, eng.caches, states) |state, maybe_buf, words| {
            const buf = maybe_buf orelse continue;
            const span = stateSpan(state, buf.floats().len / state.width, buf.floats().len, base, end);
            const cursor = if (state.kind == .sequence and state.pool_group == 0) &sequence_offset else &offset;
            span.pack(payload[cursor.*..][0..words], buf.floats());
            cursor.* += words;
        }
        const keys = try mem.alloc(usize, draft.k_rings.len);
        const values = try mem.alloc(usize, draft.v_rings.len);
        for (draft.k_rings, draft.v_rings, keys, values) |kb, vb, *k, *v| {
            // Capture the physical ring, including wraparound and padding, at native precision.
            const kn = kb.floats().len;
            const vn = vb.floats().len;
            k.* = kn;
            @memcpy(payload[offset..][0..kn], kb.floats());
            offset += kn;
            v.* = vn;
            @memcpy(payload[offset..][0..vn], vb.floats());
            offset += vn;
        }
        const key = try mem.dupe(u32, ids);
        const scope_key = try mem.dupe(u8, scope);
        return .{ .ids = key, .scope = scope_key, .states = states, .keys = keys, .values = values, .storage = storage, .payload = payload, .words = payload.len, .sequence_words = sequence_words, .bytes = payload.len * @sizeOf(f32) + storage.queryCapacity(), .recent = recent, .base = base, .parent = parent, .digest = digest };
    }

    fn residentBytes(self: *const Snapshot) usize {
        return self.bytes - (if (self.fd >= 0) self.words * @sizeOf(f32) else 0);
    }

    fn spill(self: *Snapshot) bool {
        const data = std.mem.sliceAsBytes(self.payload);
        const fd = fm_prefix_spill(data.ptr, data.len, self.sequence_words * @sizeOf(f32), &self.checksum, &self.sequence_checksum);
        if (fd < 0) return false;
        self.fd = fd;
        self.storage.child_allocator.free(self.payload);
        self.payload = &.{};
        if (linked) nano_admission_release(self.permit);
        self.permit = null;
        return true;
    }

    fn restoreStates(self: *const Snapshot, source: []const f32, eng: *exec.Engine, last: bool) void {
        var sequence_offset: usize = 0;
        var offset = self.sequence_words;
        for (self.states, eng.caches, eng.program.states) |words, dest, state| {
            const buf = dest orelse continue;
            const sequence = state.kind == .sequence and state.pool_group == 0;
            if (!last and !sequence) continue;
            const cursor = if (sequence) &sequence_offset else &offset;
            const src = source[cursor.*..][0..words];
            cursor.* += words;
            const span = stateSpan(state, buf.floats().len / state.width, buf.floats().len, self.base, self.base + self.ids.len);
            span.unpack(buf.floats(), src);
        }
    }

    fn finishRestore(self: *const Snapshot, source: []const f32, eng: *exec.Engine, draft: *dflash2.Draft) !void {
        var offset: usize = 0;
        for (self.states) |words| offset += words;
        for (self.keys, self.values, draft.k_rings, draft.v_rings) |k, v, kb, vb| {
            @memcpy(kb.floats(), source[offset..][0..k]);
            offset += k;
            @memcpy(vb.floats(), source[offset..][0..v]);
            offset += v;
        }
        std.debug.assert(offset == source.len);
        const pos: u32 = @intCast(self.base + self.ids.len);
        try eng.syncDerivedCaches(pos);
        draft.ctx_pos = pos;
        draft.history.clear();
        draft.dcut.reset();
    }
};

pub const Cache = struct {
    const max_entries = 192;
    const unit_bytes = 4 << 20;
    const Match = struct { node: ?usize = null, count: usize = 0 };
    budget_units: usize = 0,
    disk_limit: usize = 0,
    disk_bytes: usize = 0,
    disk_reads: u64 = 0,
    read_bytes: u64 = 0,
    disk_writes: u64 = 0,
    disk_failures: u64 = 0,
    last_disk_tokens: usize = 0,
    entries: [max_entries]?Snapshot = @splat(null),
    tick: u64 = 0,
    budget: ?*anyopaque = null,
    budget_skips: u64 = 0,
    evictions: u64 = 0,

    pub fn deinit(self: *Cache) void {
        for (&self.entries) |*entry| if (entry.*) |*e| e.deinit();
        if (linked) nano_admission_free(self.budget);
    }

    pub fn bytes(self: *const Cache) usize {
        var total: usize = 0;
        for (self.entries) |entry| if (entry) |e| {
            total += e.residentBytes();
        };
        return total;
    }

    fn capacityUnits(recommended: u64) usize {
        if (recommended == 0) return (1 << 30) / unit_bytes;
        return @intCast(std.math.clamp(recommended / (6 * unit_bytes), (512 << 20) / unit_bytes, (12 << 30) / unit_bytes));
    }

    fn configuredMiB(name: [*:0]const u8, fallback: usize, maximum: usize) usize {
        const value = std.c.getenv(name) orelse return fallback;
        return @min(std.fmt.parseInt(usize, std.mem.span(value), 10) catch return fallback, maximum);
    }

    pub fn initialize(self: *Cache, recommended: u64) void {
        if (self.budget_units != 0) return;
        const mib = configuredMiB("NANO_PREFIX_HOT_MIB", capacityUnits(recommended) * unit_bytes >> 20, 65536);
        self.budget_units = @max(1, mib / (unit_bytes >> 20));
        self.disk_limit = configuredMiB("NANO_PREFIX_DISK_MIB", 12288, 65536) << 20;
    }

    pub fn limitBytes(self: *const Cache) usize {
        return self.budget_units * unit_bytes;
    }

    fn hash(self: *const Cache, parent: ?usize, scope: []const u8, ids: []const u32) Digest {
        var h = Hasher.init(.{});
        if (parent) |i| {
            h.update("child");
            h.update(&self.entries[i].?.digest);
        } else {
            h.update("root");
            h.update(scope);
        }
        h.update(std.mem.sliceAsBytes(ids));
        return h.finalResult();
    }

    /// Optional short root covers common system and tool instructions below a full prefill batch.
    pub fn firstBlock(batch: usize) usize {
        const value = std.c.getenv("NANO_PREFIX_FIRST_TOKENS") orelse return batch;
        const requested = std.fmt.parseInt(usize, std.mem.span(value), 10) catch return batch;
        return switch (requested) {
            256, 512, 1024 => @min(batch, requested),
            else => batch,
        };
    }

    /// Keep the regular grid for long histories and add one reusable boundary
    /// at the end of a rendered system/tool prefix. Tiny tails do not justify
    /// copying the recurrent state a second time.
    pub fn blockLength(position: usize, batch: usize, first: usize, boundary: usize) usize {
        const regular = if (position == 0) first else batch - (position % batch);
        if (boundary >= first and boundary > position) {
            const tail = boundary - position;
            if (tail >= 128 and tail < regular) return tail;
        }
        return regular;
    }

    pub fn restore(self: *Cache, eng: *exec.Engine, draft: *dflash2.Draft, ids: []const u32, scope: []const u8, first: usize, boundary: usize) !Match {
        self.tick += 1;
        self.last_disk_tokens = 0;
        var matched: Match = .{};
        var path: [max_entries]usize = undefined;
        var depth: usize = 0;
        while (depth < path.len) {
            const size = blockLength(matched.count, eng.batch, first, boundary);
            if (size > ids.len - matched.count) break;
            const block = ids[matched.count..][0..size];
            const digest = self.hash(matched.node, scope, block);
            const index = for (self.entries, 0..) |entry, i| {
                const e = entry orelse continue;
                if (e.parent == matched.node and std.mem.eql(u8, &e.digest, &digest) and std.mem.eql(u8, e.scope, scope) and std.mem.eql(u32, e.ids, block)) break i;
            } else break;
            self.entries[index].?.recent = self.tick;
            self.entries[index].?.reused = true;
            path[depth] = index;
            depth += 1;
            matched.node = index;
            matched.count += block.len;
        }
        if (matched.node == null) return matched;
        // Restore publishes position only after the final delta. Growing in the
        // loop would copy zero valid rows from previous sequence pages, since
        // reset leaves position at zero. Reserve once before writing any page.
        try eng.ensureSequenceCapacity(@intCast(matched.count));
        // Two private destinations bound staging memory. Submit independent reads before
        // waiting for the first, and consume immutable states in prefix order.
        var begin: usize = 0;
        while (begin < depth) {
            const batch = path[begin..@min(begin + 2, depth)];
            var staging: [2]StagedRead = @splat(.{});
            defer for (&staging) |*read| read.deinit();
            for (batch, 0..) |index, i| {
                const snap = &self.entries[index].?;
                if (snap.fd >= 0) staging[i].submit(snap, index == matched.node.?);
            }
            for (batch, 0..) |index, i| {
                const snap = &self.entries[index].?;
                const source = if (snap.fd < 0) snap.payload else blk: {
                    if (!staging[i].finish()) {
                        // Drain both reads before closing any descriptors in this branch.
                        for (&staging) |*read| read.deinit();
                        self.disk_failures += 1;
                        self.removeBranch(index);
                        eng.reset();
                        draft.reset();
                        return self.restore(eng, draft, ids, scope, first, boundary);
                    }
                    self.disk_reads += 1;
                    self.read_bytes += staging[i].data.len * @sizeOf(f32);
                    self.last_disk_tokens += snap.ids.len;
                    break :blk staging[i].data;
                };
                const last = index == matched.node.?;
                snap.restoreStates(source, eng, last);
                if (last) {
                    try snap.finishRestore(source, eng, draft);
                    if (snap.fd >= 0) self.promote(snap, &staging[i], eng);
                }
            }
            begin += batch.len;
        }
        return matched;
    }

    const StagedRead = struct {
        allocator: ?Allocator = null,
        data: []f32 = &.{},
        job: ?*anyopaque = null,

        fn submit(self: *StagedRead, snapshot: *const Snapshot, full: bool) void {
            const a = snapshot.storage.child_allocator;
            self.data = a.alloc(f32, if (full) snapshot.words else snapshot.sequence_words) catch return;
            self.allocator = a;
            const destination = std.mem.sliceAsBytes(self.data);
            self.job = fm_prefix_submit(snapshot.fd, destination.ptr, destination.len, if (full) &snapshot.checksum else &snapshot.sequence_checksum);
        }

        fn finish(self: *StagedRead) bool {
            const job = self.job orelse return false;
            self.job = null;
            return fm_prefix_finish(job) == 0;
        }

        fn deinit(self: *StagedRead) void {
            if (self.job != null) _ = self.finish();
            if (self.allocator) |a| a.free(self.data);
            self.* = .{};
        }
    };

    fn effectiveLimit(self: *const Cache) usize {
        const pressure = fm_prefix_pressure();
        return if (pressure >= 4) @min(self.limitBytes(), 512 << 20) else if (pressure >= 2) @min(self.limitBytes(), 6 << 30) else self.limitBytes();
    }

    fn promote(self: *Cache, snap: *Snapshot, read: *StagedRead, eng: *exec.Engine) void {
        const used = self.bytes();
        const size = snap.words * @sizeOf(f32);
        if (used + size > self.effectiveLimit()) return;
        if (linked) {
            if (!nano_slot_fits(fm_model_admission_limit(eng.ctx.handle), fm_model_allocated(eng.ctx.handle) + used, size)) return;
            snap.permit = nano_admission_weighted(self.budget.?, std.math.divCeil(usize, snap.bytes, unit_bytes) catch unreachable) orelse return;
        }
        fm_prefix_close(snap.fd);
        snap.fd = -1;
        self.disk_bytes -= size;
        snap.payload = read.data;
        read.* = .{};
    }

    fn evictionTier(self: *const Cache, entry: *const Snapshot) u2 {
        const age = self.tick -| entry.recent;
        // Give a newly admitted document its first opportunity for reuse even
        // when all older leaves have already been hit. The window is measured
        // in cache-eligible requests and never overrides the memory limit.
        if (age <= 2) return 2;
        if (entry.reused and age <= 48) return 1;
        return 0;
    }

    fn victimIndex(self: *const Cache, protect: ?usize, hot_only: bool) ?usize {
        var victim: ?usize = null;
        for (self.entries, 0..) |entry, i| {
            const e = entry orelse continue;
            if (hot_only) {
                if (e.fd >= 0) continue;
            } else if (e.children != 0 or i == protect) continue;
            if (victim) |old| {
                const other = self.entries[old].?;
                const tier = self.evictionTier(&e);
                const other_tier = self.evictionTier(&other);
                if (tier < other_tier or (tier == other_tier and e.recent < other.recent)) victim = i;
            } else victim = i;
        }
        return victim;
    }

    fn oldestLeaf(self: *const Cache, protect: ?usize) ?usize {
        return self.victimIndex(protect, false);
    }

    fn removeBranch(self: *Cache, root: usize) void {
        for (0..max_entries) |i| {
            if (self.entries[i]) |e| if (e.parent == root) self.removeBranch(i);
        }
        self.evict(root);
    }

    fn evict(self: *Cache, i: usize) void {
        if (self.entries[i].?.parent) |p| self.entries[p].?.children -= 1;
        if (self.entries[i].?.fd >= 0) self.disk_bytes -= self.entries[i].?.words * @sizeOf(f32);
        self.entries[i].?.deinit();
        self.entries[i] = null;
        self.evictions += 1;
    }

    fn reclaim(self: *Cache, protect: ?usize, allow_spill: bool) bool {
        if (allow_spill and self.disk_limit != 0) {
            if (self.victimIndex(null, true)) |hot| {
                const snap = &self.entries[hot].?;
                const size = snap.words * @sizeOf(f32);
                if (self.disk_bytes + size <= self.disk_limit) {
                    if (snap.spill()) {
                        self.disk_bytes += size;
                        self.disk_writes += 1;
                        return true;
                    }
                    self.disk_failures += 1;
                }
            }
        }
        const victim = self.oldestLeaf(protect) orelse return false;
        self.evict(victim);
        return true;
    }

    pub fn makeSlotRoom(self: *Cache, recommended: u64, allocated: u64, estimate: u64) bool {
        if (!linked) return true;
        while (!nano_slot_fits(recommended, allocated + self.bytes(), estimate)) {
            if (!self.reclaim(null, true)) return false;
        }
        return true;
    }

    pub fn insert(self: *Cache, a: Allocator, eng: *exec.Engine, draft: *dflash2.Draft, block: []const u32, scope: []const u8, parent: ?usize) !?usize {
        const base = if (parent) |p| self.entries[p].?.base + self.entries[p].?.ids.len else 0;
        const need = sizeWords(eng, draft, base, base + block.len) * @sizeOf(f32) + block.len * @sizeOf(u32) + 65536;
        const allocated = if (linked) fm_model_allocated(eng.ctx.handle) else 0;
        const recommended = if (linked) fm_model_admission_limit(eng.ctx.handle) else 0;
        self.initialize(recommended);
        const limit = self.effectiveLimit();
        if (need > limit or (linked and !nano_slot_fits(recommended, allocated, need))) {
            self.budget_skips += 1;
            return null;
        }
        if (linked and self.budget == null) self.budget = nano_admission_new(self.budget_units - 1) orelse return error.OutOfMemory;
        var permit: ?*anyopaque = null;
        errdefer if (linked) nano_admission_release(permit);
        while (true) {
            const used = self.bytes();
            const free_slot = for (self.entries, 0..) |entry, i| {
                if (entry == null) break @as(?usize, i);
            } else null;
            if (free_slot != null and used + need <= limit and (!linked or nano_slot_fits(recommended, allocated + used, need))) {
                if (linked) permit = nano_admission_weighted(self.budget.?, std.math.divCeil(usize, need, unit_bytes) catch unreachable);
                if (!linked or permit != null) {
                    const digest = self.hash(parent, scope, block);
                    self.entries[free_slot.?] = try Snapshot.capture(a, eng, draft, block, scope, self.tick, base, parent, digest);
                    self.entries[free_slot.?].?.permit = permit;
                    if (parent) |p| self.entries[p].?.children += 1;
                    return free_slot;
                }
            }
            if (!self.reclaim(parent, free_slot != null)) {
                self.budget_skips += 1;
                return null;
            }
        }
    }
};

test "prefix eviction keeps shared ancestors and the active checkpoint" {
    const a = std.testing.allocator;
    var c: Cache = .{};
    defer c.deinit();
    for (0..4) |i| {
        c.entries[i] = .{
            .storage = std.heap.ArenaAllocator.init(a), .payload = try a.alloc(f32, 0),
            .states = &.{}, .keys = &.{}, .values = &.{}, .ids = &.{}, .scope = "",
            .base = 0, .digest = @splat(0), .bytes = 0, .recent = i, .parent = if (i == 1 or i == 2) 0 else null,
        };
    }
    try std.testing.expectEqual(@as(usize, 256), Cache.capacityUnits(0));
    try std.testing.expectEqual(@as(usize, 3072), Cache.capacityUnits(83494174720));
    c.tick = 10;
    c.entries[0].?.children = 2;
    try std.testing.expectEqual(@as(?usize, 2), c.oldestLeaf(1));
    c.entries[2].?.reused = true;
    try std.testing.expectEqual(@as(?usize, 3), c.oldestLeaf(1));
    c.entries[2].?.reused = false;
    c.entries[3].?.reused = true;
    c.entries[2].?.recent = c.tick - 1;
    try std.testing.expectEqual(@as(?usize, 3), c.oldestLeaf(1));
    c.tick += 2;
    try std.testing.expectEqual(@as(?usize, 2), c.oldestLeaf(1));
    c.evict(2);
    try std.testing.expectEqual(@as(usize, 1), c.entries[0].?.children);
    try std.testing.expectEqual(@as(?usize, 3), c.oldestLeaf(1));
    c.evict(1);
    try std.testing.expectEqual(@as(?usize, 0), c.oldestLeaf(null));
}

test "prefix disk waves verify ancestors and reject a corrupt leaf" {
    const data = [_]u8{ 3, 8, 2, 1, 9, 4, 6, 0 };
    var full: Digest = undefined;
    var ancestor: Digest = undefined;
    const fd = fm_prefix_spill(&data, data.len, 4, &full, &ancestor);
    try std.testing.expect(fd >= 0);
    defer fm_prefix_close(fd);
    var parent: [4]u8 = undefined;
    var leaf: [8]u8 = undefined;
    const job_a = fm_prefix_submit(fd, &parent, 4, &ancestor) orelse return error.OutOfMemory;
    const job_b = fm_prefix_submit(fd, &leaf, 8, &full) orelse {
        _ = fm_prefix_finish(job_a);
        return error.OutOfMemory;
    };
    const a = fm_prefix_finish(job_a);
    const b = fm_prefix_finish(job_b);
    try std.testing.expect(a == 0 and b == 0);
    try std.testing.expectEqualSlices(u8, data[0..4], &parent);
    try std.testing.expectEqualSlices(u8, &data, &leaf);
    full[0] ^= 1;
    const corrupt = fm_prefix_submit(fd, &leaf, 8, &full) orelse return error.OutOfMemory;
    try std.testing.expect(fm_prefix_finish(corrupt) != 0);
}

test "prefix APFS checksum spans multiple page waves and an unaligned tail" {
    const a = std.testing.allocator;
    const len = (1 << 20) + 4096 + 31;
    const sequence = (1 << 20) + 13;
    const src = try a.alloc(u8, len);
    defer a.free(src);
    for (src, 0..) |*byte, i| byte.* = @truncate(i ^ (i >> 12));
    var hashes: [2]Digest = undefined;
    const fd = fm_prefix_spill(src.ptr, src.len, sequence, &hashes[0], &hashes[1]);
    try std.testing.expect(fd >= 0);
    defer fm_prefix_close(fd);
    for ([_]usize{ len, sequence }, hashes) |count, hash| {
        var expected: Digest = undefined;
        Hasher.hash(src[0..count], &expected, .{});
        try std.testing.expectEqualSlices(u8, &expected, &hash);
        const dst = try a.alloc(u8, count);
        defer a.free(dst);
        const job = fm_prefix_submit(fd, dst.ptr, dst.len, &hash) orelse return error.OutOfMemory;
        try std.testing.expectEqual(@as(c_int, 0), fm_prefix_finish(job));
        try std.testing.expectEqualSlices(u8, src[0..count], dst);
    }
}

test "an optional first checkpoint rejoins full prefill batch boundaries" {
    try std.testing.expectEqual(@as(usize, 2048), Cache.blockLength(0, 2048, 2048, 0));
    try std.testing.expectEqual(@as(usize, 512), Cache.blockLength(0, 2048, 512, 0));
    try std.testing.expectEqual(@as(usize, 1536), Cache.blockLength(512, 2048, 512, 0));
    try std.testing.expectEqual(@as(usize, 1024), Cache.blockLength(1024, 2048, 1024, 0));
    try std.testing.expectEqual(@as(usize, 2048), Cache.blockLength(2048, 2048, 512, 0));
    try std.testing.expectEqual(@as(usize, 2048), Cache.blockLength(4096, 2048, 512, 0));
}

test "instruction boundary keeps the following grid aligned" {
    try std.testing.expectEqual(@as(usize, 1189), Cache.blockLength(2048, 2048, 2048, 3237));
    try std.testing.expectEqual(@as(usize, 859), Cache.blockLength(3237, 2048, 2048, 3237));
    try std.testing.expectEqual(@as(usize, 2048), Cache.blockLength(4096, 2048, 2048, 3237));
    try std.testing.expectEqual(@as(usize, 2048), Cache.blockLength(2048, 2048, 2048, 2052));
}
