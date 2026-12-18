//! Shared runtime context for the l2h Zig frontend and interpreter.
//!
//! main() initializes these once (Juicy Main supplies the Io + allocators); the
//! C-ABI fend_on_* callbacks and the evaluation pipeline read them through this
//! single namespace rather than threading context through the generated parser.

const std = @import("std");
const builtin = @import("builtin");
const file_id = @import("lib").file_id;

/// Process storage. `main` sets this to the process arena.
pub var gpa: std.mem.Allocator = undefined;

/// Owns script `into` keys and values. Individual frees must reclaim:
/// `main` passes the libc allocator, tests pass `std.testing.allocator`.
pub var script_alloc: std.mem.Allocator = undefined;

/// Default Io implementation (Juicy Main).
pub var io: std.Io = undefined;

/// Buffered stdout writer the backend writes results to. Set up by main().
pub var out: ?*std.Io.Writer = null;

/// Display name for the unit being compiled (`path`, `<query>`, or `<stdin>`).
/// Used by fehler diagnostics as the source file label.
pub var source_name: []const u8 = "<query>";

/// Full source text of the current compilation unit (not owned; set by main/tests).
pub var source_text: []const u8 = "";

/// True when any query in the compilation unit failed (file read, parse,
/// compile, or runtime). Checked by main() to set a non-zero process exit code.
pub var had_error: bool = false;

/// When true, parse and compile queries but do not interpret them.
pub var syntax_check: bool = false;

/// Open walk-root handles that `FileVal.walk` borrows. The key is the device
/// and inode of the opened directory, plus the Linux `statx` mount id, so a
/// replaced directory and a second bind mount each get their own handle.
/// A Linux walk whose mount id is missing keeps a private descriptor.
/// A query opens what it walks. `releaseUnused` closes handles no script
/// `File` still borrows; translation-unit cleanup closes the rest.
/// Row arenas free values without destructors, so only a script `into`
/// (`WalkRef.kept`) holds a handle past the query.
pub var walk_roots: WalkRoots = .{};

const DirId = struct {
    dev: u64,
    ino: u128,
    mnt_id: u64,
};

const Root = struct {
    dir: std.Io.Dir,
    /// Script `File` values that still borrow `dir`.
    kept: u32 = 0,
};

pub const WalkRoots = struct {
    map: std.AutoHashMapUnmanaged(DirId, Root) = .empty,
    /// Linux walks with no `statx` mount id. Each holds its own descriptor.
    unshared: std.ArrayList(Root) = .empty,

    /// Returns the cached duplicate of `walk_root`, or duplicates `.` relative
    /// to it (no path resolution, so roots deeper than PATH_MAX work) and
    /// caches that duplicate. `walk_root` stays owned by the caller.
    pub fn getOrOpen(
        self: *WalkRoots,
        io_: std.Io,
        gpa_: std.mem.Allocator,
        walk_root: std.Io.Dir,
    ) (std.mem.Allocator.Error || std.Io.Dir.OpenError || error{StatFailed})!std.Io.Dir {
        const id = try file_id.idOf(walk_root.handle);
        return self.openRoot(io_, gpa_, walk_root, id);
    }

    fn openRoot(
        self: *WalkRoots,
        io_: std.Io,
        gpa_: std.mem.Allocator,
        walk_root: std.Io.Dir,
        id: file_id.Id,
    ) (std.mem.Allocator.Error || std.Io.Dir.OpenError)!std.Io.Dir {
        if (cacheKey(id)) |key| {
            if (self.map.get(key)) |root| return root.dir;
            const dir = try walk_root.openDir(io_, ".", .{});
            errdefer dir.close(io_);
            try self.map.put(gpa_, key, .{ .dir = dir });
            return dir;
        }
        const dir = try walk_root.openDir(io_, ".", .{});
        errdefer dir.close(io_);
        try self.unshared.append(gpa_, .{ .dir = dir });
        return dir;
    }

    /// One more script `File` borrows `dir`. No-op when `dir` is not cached.
    pub fn retain(self: *WalkRoots, dir: std.Io.Dir) void {
        self.adjust(dir, 1);
    }

    /// Drops one script borrow. The descriptor stays open until
    /// `releaseUnused` or `deinit`.
    pub fn release(self: *WalkRoots, dir: std.Io.Dir) void {
        self.adjust(dir, -1);
    }

    fn adjust(self: *WalkRoots, dir: std.Io.Dir, delta: i32) void {
        var it = self.map.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.dir.handle == dir.handle) {
                bump(&e.value_ptr.kept, delta);
                return;
            }
        }
        for (self.unshared.items) |*root| {
            if (root.dir.handle == dir.handle) {
                bump(&root.kept, delta);
                return;
            }
        }
    }

    /// Closes handles no script `File` still borrows. Call after a query,
    /// once row values are done with them.
    pub fn releaseUnused(self: *WalkRoots, io_: std.Io) void {
        // A HashMap iterator cannot remove the current entry. Copy one key,
        // drop the iterator, then remove it. A side list of keys would allocate.
        while (self.unusedKey()) |key| {
            const kv = self.map.fetchRemove(key) orelse break;
            kv.value.dir.close(io_);
        }
        var i: usize = 0;
        while (i < self.unshared.items.len) {
            if (self.unshared.items[i].kept == 0) {
                self.unshared.items[i].dir.close(io_);
                _ = self.unshared.swapRemove(i);
            } else {
                i += 1;
            }
        }
    }

    fn unusedKey(self: *WalkRoots) ?DirId {
        var it = self.map.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.kept == 0) return e.key_ptr.*;
        }
        return null;
    }

    pub fn deinit(self: *WalkRoots, io_: std.Io, gpa_: std.mem.Allocator) void {
        var it = self.map.iterator();
        while (it.next()) |entry| entry.value_ptr.dir.close(io_);
        self.map.deinit(gpa_);
        for (self.unshared.items) |root| root.dir.close(io_);
        self.unshared.deinit(gpa_);
        self.* = .{};
    }
};

fn bump(kept: *u32, delta: i32) void {
    if (delta >= 0) {
        kept.* += @as(u32, @intCast(delta));
    } else {
        kept.* -= @as(u32, @intCast(-delta));
    }
}

/// Null when this walk must keep a private descriptor.
/// shortcut: stx_mnt_id is reused after umount, use STATX_MNT_ID_UNIQUE if a held descriptor must outlive that recycle.
fn cacheKey(id: file_id.Id) ?DirId {
    if (comptime builtin.target.os.tag == .linux) {
        return .{
            .dev = id.dev,
            .ino = id.ino,
            .mnt_id = id.mnt_id orelse return null,
        };
    }
    return .{ .dev = id.dev, .ino = id.ino, .mnt_id = 0 };
}

test "WalkRoots caches one handle per directory and deinit frees the map" {
    // Arrange
    const io_ = std.Io.Threaded.global_single_threaded.io();
    const gpa_ = std.testing.allocator;
    const base = "l2h_walk_roots_probe";
    std.Io.Dir.cwd().deleteTree(io_, base) catch {};
    defer std.Io.Dir.cwd().deleteTree(io_, base) catch {};
    try std.Io.Dir.cwd().createDir(io_, base, std.Io.Dir.Permissions.default_dir);
    var walk_root = try std.Io.Dir.cwd().openDir(io_, base, .{ .iterate = true });
    defer walk_root.close(io_);
    var f = try walk_root.createFile(io_, "x.txt", .{});
    f.close(io_);

    var roots: WalkRoots = .{};
    defer roots.deinit(io_, gpa_);

    // Act
    const id = try file_id.idOf(walk_root.handle);
    const a = try roots.getOrOpen(io_, gpa_, walk_root);
    const b = try roots.getOrOpen(io_, gpa_, walk_root);
    const st = try a.statFile(io_, "x.txt", .{});

    // Assert
    try std.testing.expectEqual(std.Io.File.Kind.file, st.kind);
    if (cacheKey(id) != null) {
        try std.testing.expectEqual(a.handle, b.handle);
        try std.testing.expectEqual(@as(u32, 1), roots.map.count());
    } else {
        try std.testing.expect(a.handle != b.handle);
        try std.testing.expectEqual(@as(u32, 0), roots.map.count());
        try std.testing.expectEqual(@as(usize, 2), roots.unshared.items.len);
        const st_b = try b.statFile(io_, "x.txt", .{});
        try std.testing.expectEqual(std.Io.File.Kind.file, st_b.kind);
    }
}

test "WalkRoots opens a new handle when the directory at a path is replaced" {
    // Arrange
    const io_ = std.Io.Threaded.global_single_threaded.io();
    const gpa_ = std.testing.allocator;
    const base = "l2h_walk_roots_replace";
    const perms = std.Io.Dir.Permissions.default_dir;
    std.Io.Dir.cwd().deleteTree(io_, base) catch {};
    defer std.Io.Dir.cwd().deleteTree(io_, base) catch {};
    try std.Io.Dir.cwd().createDir(io_, base, perms);
    var parent = try std.Io.Dir.cwd().openDir(io_, base, .{});
    defer parent.close(io_);
    try parent.createDir(io_, "sample", perms);
    {
        var sample = try parent.openDir(io_, "sample", .{});
        defer sample.close(io_);
        var f = try sample.createFile(io_, "a.txt", .{});
        defer f.close(io_);
        try f.writeStreamingAll(io_, "old");
    }

    var roots: WalkRoots = .{};
    defer roots.deinit(io_, gpa_);
    const cached_old = blk: {
        var sample = try parent.openDir(io_, "sample", .{ .iterate = true });
        defer sample.close(io_);
        break :blk try roots.getOrOpen(io_, gpa_, sample);
    };

    // Act: rename the walked directory away and create a new one at its path.
    try parent.rename("sample", parent, "sample_old", io_);
    try parent.createDir(io_, "sample", perms);
    {
        var sample = try parent.openDir(io_, "sample", .{});
        defer sample.close(io_);
        var f = try sample.createFile(io_, "a.txt", .{});
        defer f.close(io_);
        try f.writeStreamingAll(io_, "new");
    }
    var sample = try parent.openDir(io_, "sample", .{ .iterate = true });
    defer sample.close(io_);
    const cached_new = try roots.getOrOpen(io_, gpa_, sample);
    const cached_again = try roots.getOrOpen(io_, gpa_, sample);

    var new_buf: [4]u8 = undefined;
    var new_file = try cached_new.openFile(io_, "a.txt", .{});
    defer new_file.close(io_);
    const new_n = try new_file.readPositionalAll(io_, &new_buf, 0);
    var old_buf: [4]u8 = undefined;
    var old_file = try cached_old.openFile(io_, "a.txt", .{});
    defer old_file.close(io_);
    const old_n = try old_file.readPositionalAll(io_, &old_buf, 0);
    const old_shared = cacheKey(try file_id.idOf(cached_old.handle)) != null;
    const new_shared = cacheKey(try file_id.idOf(cached_new.handle)) != null;

    // Assert
    try std.testing.expectEqualStrings("new", new_buf[0..new_n]);
    try std.testing.expectEqualStrings("old", old_buf[0..old_n]);
    if (new_shared) {
        try std.testing.expectEqual(cached_new.handle, cached_again.handle);
    } else {
        try std.testing.expect(cached_new.handle != cached_again.handle);
    }
    if (old_shared and new_shared) try std.testing.expect(cached_old.handle != cached_new.handle);
    const shared_dirs: u32 = @as(u32, @intFromBool(old_shared)) + @as(u32, @intFromBool(new_shared));
    try std.testing.expectEqual(shared_dirs, roots.map.count());
    const private_opens: usize = @as(usize, @intFromBool(!old_shared)) + if (new_shared) @as(usize, 0) else 2;
    try std.testing.expectEqual(private_opens, roots.unshared.items.len);
}

test "WalkRoots releaseUnused closes query roots and keeps a retained handle" {
    // Arrange
    const io_ = std.Io.Threaded.global_single_threaded.io();
    const gpa_ = std.testing.allocator;
    const base = "l2h_walk_roots_release";
    std.Io.Dir.cwd().deleteTree(io_, base) catch {};
    defer std.Io.Dir.cwd().deleteTree(io_, base) catch {};
    try std.Io.Dir.cwd().createDir(io_, base, std.Io.Dir.Permissions.default_dir);
    var walk_root = try std.Io.Dir.cwd().openDir(io_, base, .{ .iterate = true });
    defer walk_root.close(io_);
    var f = try walk_root.createFile(io_, "x.txt", .{});
    f.close(io_);
    var roots: WalkRoots = .{};
    defer roots.deinit(io_, gpa_);

    // Act
    const dropped = try roots.getOrOpen(io_, gpa_, walk_root);
    roots.releaseUnused(io_);
    const open_after_drop = roots.map.count() + roots.unshared.items.len;
    const kept = try roots.getOrOpen(io_, gpa_, walk_root);
    roots.retain(kept);
    roots.releaseUnused(io_);
    const st = try kept.statFile(io_, "x.txt", .{});
    roots.release(kept);
    roots.releaseUnused(io_);

    // Assert
    try std.testing.expectEqual(@as(usize, 0), open_after_drop);
    try std.testing.expectEqual(std.Io.File.Kind.file, st.kind);
    try std.testing.expectEqual(@as(usize, 0), roots.map.count() + roots.unshared.items.len);
    _ = dropped;
}

test "WalkRoots separates bind mounts and keeps a private descriptor without a mount id" {
    // Arrange
    const io_ = std.Io.Threaded.global_single_threaded.io();
    const gpa_ = std.testing.allocator;
    const base = "l2h_walk_roots_mnt";
    std.Io.Dir.cwd().deleteTree(io_, base) catch {};
    defer std.Io.Dir.cwd().deleteTree(io_, base) catch {};
    try std.Io.Dir.cwd().createDir(io_, base, std.Io.Dir.Permissions.default_dir);
    var walk_root = try std.Io.Dir.cwd().openDir(io_, base, .{ .iterate = true });
    defer walk_root.close(io_);
    var roots: WalkRoots = .{};
    defer roots.deinit(io_, gpa_);
    const mount_a: file_id.Id = .{ .dev = 1, .ino = 2, .mnt_id = 10 };
    const mount_b: file_id.Id = .{ .dev = 1, .ino = 2, .mnt_id = 11 };

    // Act
    const a = try roots.openRoot(io_, gpa_, walk_root, mount_a);
    const a_again = try roots.openRoot(io_, gpa_, walk_root, mount_a);
    const b = try roots.openRoot(io_, gpa_, walk_root, mount_b);

    // Assert
    if (comptime builtin.target.os.tag == .linux) {
        try std.testing.expectEqual(a.handle, a_again.handle);
        try std.testing.expect(a.handle != b.handle);
        try std.testing.expectEqual(@as(u32, 2), roots.map.count());
        const missing: file_id.Id = .{ .dev = 1, .ino = 2, .mnt_id = null };
        const p1 = try roots.openRoot(io_, gpa_, walk_root, missing);
        const p2 = try roots.openRoot(io_, gpa_, walk_root, missing);
        try std.testing.expect(p1.handle != p2.handle);
        try std.testing.expect(p1.handle != a.handle);
        try std.testing.expectEqual(@as(usize, 2), roots.unshared.items.len);
        try std.testing.expect(cacheKey(missing) == null);
    } else {
        try std.testing.expectEqual(a.handle, a_again.handle);
        try std.testing.expectEqual(a.handle, b.handle);
        try std.testing.expectEqual(@as(u32, 1), roots.map.count());
        try std.testing.expectEqual(@as(usize, 0), roots.unshared.items.len);
    }
}

/// Convenience accessor that assumes main() has wired `out`.
pub fn writer() *std.Io.Writer {
    return out orelse {
        std.debug.print("l2h: stdout writer not initialized\n", .{});
        @panic("l2h state.out is null");
    };
}
