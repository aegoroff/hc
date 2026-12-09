const std = @import("std");
const builtin = @import("builtin");

/// Identity of an open file or directory descriptor.
/// Callers pick the fields they compare: a report matches `dev` and `ino`,
/// while a Linux walk also needs `mnt_id` to tell bind mounts apart.
pub const Id = struct {
    dev: u64,
    ino: u128,
    /// Linux `statx` mount id. Null when the kernel left `STATX_MNT_ID`
    /// clear, and on every other OS.
    mnt_id: ?u64 = null,
};

/// Device, inode, and Linux mount id of `handle`.
pub fn idOf(handle: std.posix.fd_t) error{StatFailed}!Id {
    switch (comptime builtin.target.os.tag) {
        .windows => {
            const windows = std.os.windows;
            const FileIdInfo = extern struct { volume: u64, id: [16]u8 };
            const api = struct {
                extern "kernel32" fn GetFileInformationByHandleEx(windows.HANDLE, c_int, *FileIdInfo, windows.DWORD) callconv(.winapi) windows.BOOL;
            };
            var info: FileIdInfo = undefined;
            if (api.GetFileInformationByHandleEx(handle, 18, &info, @sizeOf(FileIdInfo)) == .FALSE) return error.StatFailed;
            return .{ .dev = info.volume, .ino = std.mem.readInt(u128, &info.id, .little) };
        },
        .linux => {
            const linux = std.os.linux;
            var stat: linux.Statx = undefined;
            const mask: linux.STATX = .{ .INO = true, .MNT_ID = true };
            while (true) switch (linux.errno(linux.statx(handle, "", linux.AT.EMPTY_PATH, mask, &stat))) {
                .SUCCESS => {
                    if (!stat.mask.INO) return error.StatFailed;
                    return .{
                        .dev = (@as(u64, stat.dev_major) << 32) | stat.dev_minor,
                        .ino = stat.ino,
                        .mnt_id = if (stat.mask.MNT_ID) stat.mnt_id else null,
                    };
                },
                .INTR => continue,
                else => return error.StatFailed,
            };
        },
        else => {
            var stat: std.c.Stat = undefined;
            const fstat = if (std.posix.lfs64_abi) std.c.fstat64 else std.c.fstat;
            while (true) switch (std.posix.errno(fstat(handle, &stat))) {
                .SUCCESS => return .{
                    .dev = deviceId(@TypeOf(stat.dev), stat.dev),
                    .ino = @intCast(stat.ino),
                },
                .INTR => continue,
                else => return error.StatFailed,
            };
        },
    }
}

fn deviceId(comptime Dev: type, dev: Dev) u64 {
    return if (@typeInfo(Dev).int.signedness == .unsigned)
        @intCast(dev)
    else
        @bitCast(@as(i64, dev));
}

test "deviceId preserves unsigned high bits and signed device identifiers" {
    // Arrange
    const unsigned: u64 = std.math.maxInt(u64);
    const signed: i32 = -1;

    // Act
    const unsigned_id = deviceId(u64, unsigned);
    const signed_id = deviceId(i32, signed);
    const positive_id = deviceId(i32, 42);

    // Assert
    try std.testing.expectEqual(std.math.maxInt(u64), unsigned_id);
    try std.testing.expectEqual(std.math.maxInt(u64), signed_id);
    try std.testing.expectEqual(@as(u64, 42), positive_id);
}

test "idOf matches two descriptors of one directory" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const perms = std.Io.Dir.Permissions.default_dir;
    var parent = std.testing.tmpDir(.{});
    defer parent.cleanup();
    try parent.dir.createDir(io, "a", perms);
    try parent.dir.createDir(io, "b", perms);
    var a = try parent.dir.openDir(io, "a", .{});
    defer a.close(io);
    var b = try parent.dir.openDir(io, "b", .{});
    defer b.close(io);
    var a_again = try parent.dir.openDir(io, "a", .{});
    defer a_again.close(io);

    // Act
    const id_a = try idOf(a.handle);
    const id_b = try idOf(b.handle);
    const id_a_again = try idOf(a_again.handle);

    // Assert
    try std.testing.expect(id_a.dev != id_b.dev or id_a.ino != id_b.ino);
    try std.testing.expectEqual(id_a.dev, id_a_again.dev);
    try std.testing.expectEqual(id_a.ino, id_a_again.ino);
    try std.testing.expectEqual(id_a.mnt_id, id_a_again.mnt_id);
}
