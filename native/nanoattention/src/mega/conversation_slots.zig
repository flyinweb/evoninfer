//! One active Metal executor borrows scratch for independent Qwen text sequences.
const std = @import("std");
const exec = @import("exec.zig");
const dflash2 = @import("dflash2.zig");
const gpu = @import("gpu.zig");

const Allocator = std.mem.Allocator;
const prefix = @import("prompt_prefix.zig");
const linked = prefix.linked;
extern "c" fn nano_admission_new(usize) ?*anyopaque;
extern "c" fn nano_admission_take(*anyopaque) ?*anyopaque;
extern "c" fn nano_admission_release(?*anyopaque) void;
extern "c" fn nano_admission_free(?*anyopaque) void;
extern "c" fn nano_slot_fits(u64, u64, u64) bool;
extern "c" fn fm_prefix_pressure() c_int;
extern "c" fn fm_model_allocated(*anyopaque) u64;
extern "c" fn fm_model_admission_limit(*anyopaque) u64;

pub const Sequence = struct {
    engine: *exec.Engine,
    draft: ?*dflash2.Draft,
    permit: ?*anyopaque = null,
};

pub const Slots = struct {
    pub const maximum = 8;
    active: u32 = 0,
    extra: [maximum - 1]?Sequence = @splat(null),
    count: u32 = 1,
    histories: [maximum]std.ArrayList(u32) = @splat(.empty),
    // Large batch-capacity Metal rings are shared. Inactive sequences retain
    // exactly the rows their next convolution can read, in physical wrap order.
    ring_tails: [maximum]std.ArrayList(f32) = @splat(.empty),
    ring_workspace_bytes: usize = 0,
    resident_admission: ?*anyopaque = null,
    allocation_estimate: u64 = 0,
    prefixes: @import("prompt_prefix.zig").Cache = .{},

    fn saveRings(self: *Slots, a: Allocator, engine: *exec.Engine) !void {
        const tail = &self.ring_tails[self.active];
        var words: usize = 0;
        var workspace: usize = 0;
        for (engine.program.states, engine.caches) |state, optional| {
            if (state.kind != .ring) continue;
            const buf = optional orelse continue;
            const span = prefix.stateSpan(state, buf.floats().len / state.width, buf.floats().len, 0, engine.position);
            words += span.first + span.second;
            workspace += buf.len;
        }
        self.ring_workspace_bytes = workspace;
        try tail.resize(a, words);
        var offset: usize = 0;
        for (engine.program.states, engine.caches) |state, optional| {
            if (state.kind != .ring) continue;
            const buf = optional orelse continue;
            const span = prefix.stateSpan(state, buf.floats().len / state.width, buf.floats().len, 0, engine.position);
            const count = span.first + span.second;
            span.pack(tail.items[offset..][0..count], buf.floats());
            offset += count;
        }
    }

    fn restoreRings(self: *const Slots, which: usize, engine: *exec.Engine) void {
        if (engine.position == 0) return;
        const data = self.ring_tails[which].items;
        var offset: usize = 0;
        for (engine.program.states, engine.caches) |state, optional| {
            if (state.kind != .ring) continue;
            const buf = optional orelse continue;
            const span = prefix.stateSpan(state, buf.floats().len / state.width, buf.floats().len, 0, engine.position);
            const count = span.first + span.second;
            span.unpack(buf.floats(), data[offset..][0..count]);
            offset += count;
        }
        std.debug.assert(offset == data.len);
    }

    pub fn parkedRingBytes(self: *const Slots) usize {
        var total: usize = 0;
        for (self.ring_tails) |tail| total += tail.capacity * @sizeOf(f32);
        return total;
    }

    fn estimateSlot(self: *const Slots, engine: *exec.Engine) u64 {
        return if (self.allocation_estimate > 0) self.allocation_estimate else engine.stateBytes(0).allocated + (3 << 29);
    }

    pub fn canGrow(self: *const Slots, engine: *exec.Engine) bool {
        if (self.count == maximum) return false;
        if (!linked) return true;
        if (fm_prefix_pressure() >= 4) return false;
        return nano_slot_fits(fm_model_admission_limit(engine.ctx.handle),
            fm_model_allocated(engine.ctx.handle), self.estimateSlot(engine));
    }

    pub fn deinit(self: *Slots, a: Allocator) void {
        for (&self.histories) |*history| history.deinit(a);
        for (&self.ring_tails) |*tail| tail.deinit(a);
        self.prefixes.deinit();
        for (self.extra) |entry| if (entry) |seq| {
            if (seq.draft) |d| d.deinit();
            seq.engine.deinit();
            a.destroy(seq.engine);
            if (linked) nano_admission_release(seq.permit);
        };
        if (linked) nano_admission_free(self.resident_admission);
    }

    pub fn select(self: *Slots, a: Allocator, primary: *exec.Engine, draft: ?*dflash2.Draft, which: u32) !Sequence {
        if (which > self.extra.len) return error.InvalidConversationSlot;
        const first: Sequence = .{ .engine = primary, .draft = draft };
        if (which == self.active) return if (which == 0) first else self.extra[which - 1].?;

        const source = draft orelse return error.SlotsRequireQwen4Dflash;
        if (!std.mem.startsWith(u8, primary.program.meta.model_type, "qwen4") or primary.mrope_enabled)
            return error.UnsupportedConversationSlotModel;
        const previous = if (self.active == 0) primary else self.extra[self.active - 1].?.engine;
        try previous.d2Settle();
        if (gpu.pending(previous.ctx) != 0) try gpu.drain(previous.ctx, 0);
        try self.saveRings(a, previous);
        if (which != 0 and self.extra[which - 1] == null) {
            if (!self.canGrow(primary) or (linked and !self.prefixes.makeSlotRoom(fm_model_admission_limit(primary.ctx.handle),
                fm_model_allocated(primary.ctx.handle), self.estimateSlot(primary)))) return error.InsufficientMetalHeadroom;
            var permit: ?*anyopaque = null;
            if (linked) {
                if (self.resident_admission == null) self.resident_admission = nano_admission_new(self.extra.len - 1);
                permit = nano_admission_take(self.resident_admission orelse return error.OutOfMemory) orelse return error.NoResidentPermit;
            }
            errdefer if (linked) nano_admission_release(permit);
            const before = if (linked) fm_model_allocated(primary.ctx.handle) else 0;
            const engine = try a.create(exec.Engine);
            errdefer a.destroy(engine);
            engine.* = try primary.sibling(a);
            errdefer engine.deinit();
            const other_draft = try source.sibling(engine);
            self.extra[which - 1] = .{ .engine = engine, .draft = other_draft, .permit = permit };
            if (linked) self.allocation_estimate = @max(self.allocation_estimate, fm_model_allocated(primary.ctx.handle) -| before);
            self.count += 1;
        }
        const next = if (which == 0) first else self.extra[which - 1].?;
        self.restoreRings(which, next.engine);
        self.active = which;
        return next;
    }
};
