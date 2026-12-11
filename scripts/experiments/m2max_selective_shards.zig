//! One aligned copy for hot decoder tensors, page views of immutable sparse tables.
const std = @import("std");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");

extern "c" fn getpagesize() c_int;

pub const Binding = struct { buffer: metal.Buffer, offset: usize };

const Entry = struct {
    name: []const u8,
    tensor: st.Tensor,
    file_backed: bool,
    dest: usize = 0,

    fn before(_: void, left: Entry, right: Entry) bool {
        return left.tensor.offset < right.tensor.offset;
    }
};

pub const Views = struct {
    allocator: std.mem.Allocator,
    hot: ?metal.Buffer = null,
    files: std.ArrayList(metal.Buffer) = .empty,
    binding: std.StringHashMapUnmanaged(Binding) = .empty,
    copied: usize = 0,
    verified: usize = 0,
    mapped: usize = 0,
    file_logical: usize = 0,
    file_tensors: usize = 0,
    hot_padding: usize = 0,

    pub fn deinit(self: *Views) void {
        self.binding.deinit(self.allocator);
        for (self.files.items) |file| file.deinit();
        self.files.deinit(self.allocator);
        if (self.hot) |hot| hot.deinit();
    }

    pub fn resident(self: *const Views, ctx: metal.Context) !void {
        if (self.hot) |hot| try ctx.resident(hot);
        for (self.files.items) |file| try ctx.resident(file);
    }

    pub fn init(a: std.mem.Allocator, ctx: metal.Context, src: metal.Mapping, header: *const st.Header, audit: bool) !Views {
        var self: Views = .{ .allocator = a };
        errdefer self.deinit();
        var entries: std.ArrayList(Entry) = .empty;
        defer entries.deinit(a);
        var it = header.tensors.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            const sparse = std.mem.indexOf(u8, name, ".ple.ple_embedding.ngram_embedding.") != null;
            const vision = std.mem.startsWith(u8, name, "model.vision_tower.");
            try entries.append(a, .{ .name = name, .tensor = kv.value_ptr.*, .file_backed = sparse or vision });
        }
        if (entries.items.len == 0) return error.EmptyAlignedShard;
        std.mem.sort(Entry, entries.items, {}, Entry.before);
        var hot_len: usize = 0;
        for (entries.items) |*e| {
            if (e.file_backed) continue;
            e.dest = (try std.math.add(usize, hot_len, 15)) & ~@as(usize, 15);
            hot_len = try std.math.add(usize, e.dest, e.tensor.len);
            self.copied += e.tensor.len;
        }
        self.hot_padding = hot_len - self.copied;
        if (hot_len > 0) self.hot = try ctx.allocBytes(hot_len);
        const page: usize = @intCast(getpagesize());
        if (!std.math.isPowerOfTwo(page)) return error.UnsupportedPageSize;
        var i: usize = 0;
        while (i < entries.items.len) {
            const e = entries.items[i];
            if (!e.file_backed) {
                const hot = self.hot orelse return error.EmptyAlignedTensor;
                @memcpy(hot.structs(u8)[e.dest..][0..e.tensor.len], src.bytes[e.tensor.offset..][0..e.tensor.len]);
                try self.binding.put(a, e.name, .{ .buffer = hot, .offset = e.dest });
                i += 1;
                continue;
            }
            const first = i;
            while (i < entries.items.len and entries.items[i].file_backed) i += 1;
            const last = entries.items[i - 1].tensor;
            const lo = e.tensor.offset & ~(page - 1);
            const end = try std.math.add(usize, last.offset, last.len);
            const hi = (try std.math.add(usize, end, page - 1)) & ~(page - 1);
            if (hi > src.mapped_length or end > src.bytes.len or hi <= lo) return error.InvalidShardPageSpan;
            try self.files.ensureUnusedCapacity(a, 1);
            // The owning Shard keeps the entire source mmap until all views release.
            const file = try ctx.wrap(.{ .bytes = src.bytes[lo..end], .mapped_length = hi - lo });
            self.files.appendAssumeCapacity(file);
            self.mapped += hi - lo;
            for (entries.items[first..i]) |slot| {
                try self.binding.put(a, slot.name, .{ .buffer = file, .offset = slot.tensor.offset - lo });
                self.file_logical += slot.tensor.len;
                self.file_tensors += 1;
            }
        }
        if (audit) {
            for (entries.items) |e| {
                const bound = self.binding.get(e.name) orelse return error.MissingShardBinding;
                const actual = bound.buffer.structs(u8)[bound.offset..][0..e.tensor.len];
                if (!std.mem.eql(u8, actual, src.bytes[e.tensor.offset..][0..e.tensor.len])) return error.AlignedShardMismatch;
                self.verified += e.tensor.len;
            }
        }
        return self;
    }
};
