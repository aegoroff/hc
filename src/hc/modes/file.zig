const std = @import("std");
const builtin = @import("builtin");
const lib = @import("lib");
const hashes = @import("hashes");
const t = @import("types");
const Report = @import("../report.zig").Report;

/// Why a file produced no digest.
pub const FileFailure = enum {
    invalid_search_hash,
    offset_past_eof,
    open,
    stat,
    read,

    /// Reason printed after `path | ` in every output format.
    pub fn message(self: FileFailure) []const u8 {
        return switch (self) {
            .invalid_search_hash => "invalid search hash",
            .offset_past_eof => t.OFFSET_TOO_BIG,
            .open => "open error",
            .stat => "stat error",
            .read => "read error",
        };
    }
};

/// Digest of one file with its timing and search verdict.
pub const FileHashed = struct {
    digest: FileDigest,
    time: lib.Time = .{},
    /// Set only when a search hash (`-m` / `--search`) was given.
    matches: ?bool = null,
};

/// Result of hashing one file: a digest or the reason there is none.
pub const FileOutcome = union(enum) {
    hashed: FileHashed,
    failed: FileFailure,
};

/// How a file outcome is printed.
pub const OutputFormat = enum {
    /// `path | size [| time] | digest`, or the `-m` verdict instead of the digest.
    listing,
    /// `name    digest` (`--sfv`).
    sfv,
    /// `digest path` (`-c`).
    checksum,
    /// `path | size`, matching files only (dir search).
    search,

    pub fn fromOptions(opts: *const t.FileOptions) OutputFormat {
        if (opts.result_in_sfv) return .sfv;
        if (opts.is_verify) return .checksum;
        return .listing;
    }

    /// Whether lines in this format show the `-m` / `--search` verdict.
    /// `-m` is ignored (not even parsed) in formats that do not.
    pub fn usesVerdict(self: OutputFormat) bool {
        return switch (self) {
            .listing, .search => true,
            .sfv, .checksum => false,
        };
    }
};

pub const FileWindow = t.FileWindow;
pub const FileDigest = t.FileDigest;
pub const FileDigestError = t.FileDigestError;

/// POSIX fallback for `error.NameTooLong`: opens `sub_path` one '/'-component
/// at a time, so every openat path argument stays under PATH_MAX even when
/// the whole path does not. Intermediate components open as directories; the
/// last inherits `final_flags`. An absolute path starts at an open `/`.
/// `AT.FDCWD` would resolve the first component against the working directory
/// and hash a different file when that relative path exists.
fn openLongRel(dir: std.Io.Dir, sub_path: []const u8, final_flags: std.posix.O) std.posix.OpenError!std.Io.File {
    const absolute = sub_path.len > 0 and sub_path[0] == '/';
    const root_fd: ?std.posix.fd_t = if (absolute)
        try std.posix.openat(std.posix.AT.FDCWD, "/", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, 0)
    else
        null;
    defer if (root_fd) |fd| {
        _ = std.posix.system.close(fd);
    };
    var cur: std.posix.fd_t = if (root_fd) |fd| fd else dir.handle;
    var opened: ?std.posix.fd_t = null;
    errdefer if (opened) |fd| {
        _ = std.posix.system.close(fd);
    };
    var rest = sub_path;
    while (true) {
        const sep = std.mem.findScalar(u8, rest, '/');
        const comp = if (sep) |i| rest[0..i] else rest;
        const tail = if (sep) |i| rest[i + 1 ..] else "";
        if (comp.len > 0) {
            var flags = if (tail.len == 0) final_flags else std.posix.O{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true };
            // A trailing slash means the last component must be a directory,
            // exactly as in a single open() of the whole path.
            if (tail.len == 0 and sub_path[sub_path.len - 1] == '/') flags.DIRECTORY = true;
            const fd = try std.posix.openat(cur, comp, flags, 0);
            if (opened) |old| {
                _ = std.posix.system.close(old);
            }
            opened = fd;
            cur = fd;
        }
        if (tail.len == 0) break;
        rest = tail;
    }
    const fd = opened orelse return error.FileNotFound;
    opened = null;
    return .{ .handle = fd, .flags = .{ .nonblocking = final_flags.NONBLOCK } };
}

/// Blocking open for hashing reads, with the long-path fallback.
fn openForRead(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) error{OpenFailed}!std.Io.File {
    if (std.mem.findScalar(u8, sub_path, 0) != null) return error.OpenFailed;
    if (comptime builtin.target.os.tag == .windows)
        return dir.openFile(io, sub_path, .{}) catch return error.OpenFailed;
    return dir.openFile(io, sub_path, .{}) catch |err| switch (err) {
        error.NameTooLong => openLongRel(dir, sub_path, .{ .CLOEXEC = true }) catch return error.OpenFailed,
        else => return error.OpenFailed,
    };
}

/// Probe open for kind/size checks. O_NONBLOCK keeps open() of a FIFO from
/// blocking until a writer appears, so the caller can see its real kind and
/// reject it. Hashing reads (`createFileDigest`) intentionally keep the
/// regular blocking open.
fn openProbe(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) t.PathError!std.Io.File {
    if (std.mem.findScalar(u8, sub_path, 0) != null) return error.OpenFailed;
    if (comptime builtin.target.os.tag == .windows)
        return dir.openFile(io, sub_path, .{}) catch return error.OpenFailed;
    const flags: std.posix.O = .{ .NONBLOCK = true, .CLOEXEC = true };
    const fd = std.posix.openat(dir.handle, sub_path, flags, 0) catch |err| switch (err) {
        error.NameTooLong => return openLongRel(dir, sub_path, flags) catch return error.OpenFailed,
        else => return error.OpenFailed,
    };
    return .{ .handle = fd, .flags = .{ .nonblocking = true } };
}

/// Kind of the entry at `dir` + `sub_path` (following symlinks).
pub fn pathKind(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) t.PathError!std.Io.File.Kind {
    var file = try openProbe(io, dir, sub_path);
    defer file.close(io);
    const st = file.stat(io) catch return error.StatFailed;
    return st.kind;
}

/// Size of the file at `dir` + `sub_path`. When stat reports 0 (procfs,
/// pipes) the file is read to EOF and the bytes counted, like
/// `createFileDigest` does.
pub fn fileSize(io: std.Io, dir: std.Io.Dir, sub_path: []const u8) t.PathError!u64 {
    var file = try openProbe(io, dir, sub_path);
    defer file.close(io);
    const st = file.stat(io) catch return error.StatFailed;
    if (st.size != 0) return st.size;
    var buf: [16 * 1024]u8 = undefined;
    var reader: WindowReader = .{ .file = file, .io = io, .pos = 0 };
    var total: u64 = 0;
    while (true) {
        const got = reader.read(&buf) catch return error.ReadFailed;
        if (got == 0) return total;
        total += got;
    }
}

/// Digest of a file window. `dir` + `sub_path` locate a filesystem file, not
/// text to hash. Presentation (SFV, timing, `-m`) stays in `hashFile` /
/// `writeOutcome`. Reads until EOF or `limit` rather than trusting the stat
/// size, which is 0 for pipes and procfs files.
pub fn createFileDigest(
    h: *const hashes.HashDefinition,
    dir: std.Io.Dir,
    sub_path: []const u8,
    window: FileWindow,
    io: std.Io,
) FileDigestError!FileDigest {
    var file = try openForRead(io, dir, sub_path);
    defer file.close(io);

    const st = file.stat(io) catch return error.StatFailed;
    const offset_u: u64 = @intCast(@max(window.offset, 0));
    const limit_u: u64 = if (window.limit <= 0)
        std.math.maxInt(u64)
    else
        @intCast(window.limit);

    var result: FileDigest = .{
        .len = h.hash_length,
        .file_size = st.size,
    };
    const window_read = try hashFileWindow(file, io, h, st.size, limit_u, offset_u, result.bytes[0..h.hash_length]);
    if (st.size == 0 and window_read.bytes > 0) result.file_size = offset_u + window_read.bytes;
    return result;
}

/// Sequential reader over a file window. Positional reads keep regular
/// files independent of the descriptor position; pipes and terminals cannot
/// seek, so the first `Unseekable` switches to streaming reads and skips the
/// window offset by reading it.
const WindowReader = struct {
    file: std.Io.File,
    io: std.Io,
    pos: u64,
    streaming: bool = false,

    /// Fills at most `buf.len` bytes; 0 means end of file.
    fn read(self: *WindowReader, buf: []u8) FileDigestError!usize {
        if (!self.streaming) {
            if (self.file.readPositional(self.io, &.{buf}, self.pos)) |got| {
                self.pos += got;
                return got;
            } else |err| switch (err) {
                error.Unseekable => {
                    self.streaming = true;
                    try self.skip(self.pos, buf);
                },
                else => return error.ReadFailed,
            }
        }
        return self.readStream(buf);
    }

    fn readStream(self: *WindowReader, buf: []u8) FileDigestError!usize {
        return self.file.readStreaming(self.io, &.{buf}) catch |err| switch (err) {
            error.EndOfStream => 0,
            else => error.ReadFailed,
        };
    }

    /// Discards `count` leading stream bytes through `scratch`. Stops early
    /// at EOF; the next `read` then returns 0.
    fn skip(self: *WindowReader, count: u64, scratch: []u8) FileDigestError!void {
        var left = count;
        while (left > 0) {
            const got = try self.readStream(scratch[0..@intCast(@min(scratch.len, left))]);
            if (got == 0) return;
            left -= got;
        }
    }
};

const WindowRead = struct {
    /// Bytes hashed.
    bytes: u64,
};

fn hashFileWindow(
    file: std.Io.File,
    io: std.Io,
    hash_def: *const hashes.HashDefinition,
    file_size: u64,
    limit: u64,
    offset: u64,
    digest: []u8,
) FileDigestError!WindowRead {
    // Stack context avoids a per-file heap allocation; the read buffer uses
    // the page allocator so it is returned to the OS even when the caller
    // passes a process-wide arena (whose .free is a no-op).
    var ctx_storage: [t.MAX_CONTEXT_SIZE]u8 align(t.MAX_CONTEXT_ALIGN) = std.mem.zeroes([t.MAX_CONTEXT_SIZE]u8);
    const ctx_ptr: *anyopaque = @ptrCast(&ctx_storage);
    hash_def.init(ctx_ptr);

    // A zero stat size is unknown, not empty (pipes, procfs): use a full buffer.
    const known_size = if (file_size == 0) t.FILE_BIG_BUFFER_SIZE else file_size;
    const page_size: usize = @intCast(@max(@min(limit, known_size, t.FILE_BIG_BUFFER_SIZE), 1));
    const read_buf = std.heap.page_allocator.alloc(u8, page_size) catch return error.OutOfMemory;
    defer std.heap.page_allocator.free(read_buf);

    var reader: WindowReader = .{ .file = file, .io = io, .pos = offset };
    var total_read: u64 = 0;
    while (total_read < limit) {
        const remaining = limit - total_read;
        const want: usize = @intCast(@min(page_size, remaining));
        const got = try reader.read(read_buf[0..want]);
        if (got == 0) break;
        hash_def.update(ctx_ptr, read_buf.ptr, got);
        total_read += got;
    }
    // limit is at least 1, so an empty first read at a non-zero offset means
    // the offset is at or past EOF.
    if (offset > 0 and total_read == 0) return error.OffsetPastEof;

    hash_def.final(ctx_ptr, digest.ptr);
    return .{ .bytes = total_read };
}

/// Hashes the `opts.offset` / `opts.limit` window of the file at
/// `dir` + `sub_path` and, when `opts.hash` is non-empty, compares the digest
/// against it.
pub fn hashFile(
    hash_def: *const hashes.HashDefinition,
    dir: std.Io.Dir,
    sub_path: []const u8,
    opts: *const t.FileOptions,
    io: std.Io,
) error{OutOfMemory}!FileOutcome {
    var expected: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    const search = if (opts.hash) |s| (if (s.len > 0) s else null) else null;
    if (search) |s| {
        // File/dir `-b` is output-only (C fhash_to_digest always took hex). Hash
        // mode uses `-b` for input Base64; do not reuse that here.
        t.parseSearchHash(s, false, hash_def, &expected) catch return .{ .failed = .invalid_search_hash };
    }

    const started = std.Io.Clock.awake.now(io);
    const digest = createFileDigest(hash_def, dir, sub_path, .{
        .offset = opts.offset,
        .limit = opts.limit,
    }, io) catch |err| return switch (err) {
        error.OffsetPastEof => .{ .failed = .offset_past_eof },
        error.OpenFailed => .{ .failed = .open },
        error.StatFailed => .{ .failed = .stat },
        error.ReadFailed => .{ .failed = .read },
        error.OutOfMemory => error.OutOfMemory,
    };
    return .{ .hashed = .{
        .digest = digest,
        .time = lib.elapsedSince(io, started),
        .matches = if (search != null) std.mem.eql(u8, digest.slice(), expected[0..digest.len]) else null,
    } };
}

/// Prints the line for `outcome` in `format`. A failure prints
/// `path | reason` in every format; a search non-match prints nothing.
pub fn writeOutcome(
    out: *std.Io.Writer,
    path: []const u8,
    outcome: *const FileOutcome,
    format: OutputFormat,
    opts: *const t.FileOptions,
) t.RunError!void {
    const sep = t.FILE_INFO_COLUMN_SEPARATOR;
    const res = switch (outcome.*) {
        .failed => |failure| {
            try lib.writeLineText(out, path, true);
            return out.print("{s}{s}\n", .{ sep, failure.message() });
        },
        .hashed => |*h| h,
    };

    var hash_buf: [t.MAX_DIGEST_SIZE * 2 + 8]u8 = undefined;
    const hash_repr = t.formatHash(res.digest.slice(), opts.low_case, opts.is_base64, &hash_buf);

    var size_buf: [64]u8 = undefined;
    var size_writer: std.Io.Writer = .fixed(&size_buf);
    try lib.formatSize(res.digest.file_size, &size_writer);
    const size_str = std.Io.Writer.buffered(&size_writer);

    switch (format) {
        .sfv => {
            try lib.writeLineText(out, std.Io.Dir.path.basename(path), false);
            try out.print("{s}{s}\n", .{ t.SFV_SEPARATOR, hash_repr });
        },
        .checksum => {
            try lib.writeChecksumMarker(out, path);
            try out.print("{s}{s}", .{ hash_repr, t.CHECKSUM_SEPARATOR });
            try lib.writeLineText(out, path, false);
            try out.writeByte('\n');
        },
        .search => if (res.matches orelse false) {
            try lib.writeLineText(out, path, true);
            try out.print("{s}{s}\n", .{ sep, size_str });
        },
        .listing => {
            // With -m the verdict replaces the digest at the end of the line.
            const tail = if (res.matches) |m| (if (m) t.VALID else t.INVALID) else hash_repr;
            try lib.writeLineText(out, path, true);
            try out.print("{s}{s}", .{ sep, size_str });
            if (opts.show_time) {
                var time_buf: [96]u8 = undefined;
                var time_writer: std.Io.Writer = .fixed(&time_buf);
                try lib.formatTime(res.time, &time_writer);
                try out.print("{s}{s}", .{ sep, std.Io.Writer.buffered(&time_writer) });
            }
            try out.print("{s}{s}\n", .{ sep, tail });
        },
    }
}

/// Hashes `ref` and commits its line to `report`. Open/stat go through
/// `ref.dir` + `ref.name`; `ref.path` is display-only. A failed file counts
/// against the run.
pub fn hashIntoReport(
    report: *Report,
    ref: t.FileRef,
    opts: *const t.FileOptions,
    format: OutputFormat,
    hash_def: *const hashes.HashDefinition,
) t.RunError!void {
    var effective = opts.*;
    if (!format.usesVerdict()) effective.hash = null;
    const outcome = try hashFile(hash_def, ref.dir, ref.name, &effective, report.env.io);
    try writeOutcome(report.writer(), ref.path, &outcome, format, opts);
    const ok = switch (outcome) {
        .failed => false,
        .hashed => |res| format != .listing or (res.matches orelse true),
    };
    try report.commit(ok);
}

const FileJob = struct {
    ctx: *const t.FileCtx,
    hash_def: *const hashes.HashDefinition,

    fn run(job: FileJob, report: *Report) t.RunError!void {
        const opts = &job.ctx.opts;
        const cwd = std.Io.Dir.cwd();
        if (!try report.protectInput(cwd, job.ctx.file_path, job.ctx.file_path, false)) return;
        try hashIntoReport(report, .{
            .dir = cwd,
            .name = job.ctx.file_path,
            .path = job.ctx.file_path,
        }, opts, .fromOptions(opts), job.hash_def);
    }
};

/// Hashes one file. Returns `error.ProcessingFailed` when the file or the
/// `-o` save failed; the reason is already printed.
pub fn fileRun(
    ctx: *t.FileCtx,
    env: t.RunEnv,
    hash_def: *const hashes.HashDefinition,
) t.RunError!void {
    const job: FileJob = .{ .ctx = ctx, .hash_def = hash_def };
    return Report.run(env, ctx.opts.save_result_path, job, FileJob.run);
}

fn writeTempFile(io: std.Io, path: []const u8, content: []const u8) !void {
    var f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    try f.writeStreamingAll(io, content);
}

test "fileRun hashes a temp file (tiger)" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_file_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{ .opts = .{}, .file_path = path };

    // Act
    try fileRun(&fctx, env, hashes.getHash("tiger").?);

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("tiger").?, "hello", expected_digest[0..24]);
    var exp_buf: [64]u8 = undefined;
    const exp_hex = t.hashToHex(expected_digest[0..24], false, &exp_buf);

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}5 bytes{s}{s}\n", .{ path, t.FILE_INFO_COLUMN_SEPARATOR, t.FILE_INFO_COLUMN_SEPARATOR, exp_hex }),
        got,
    );
}

test "fileRun partial hash with offset and limit" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_partial_probe.txt";
    try writeTempFile(io, path, "0123456789");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{
            .offset = 2,
            .limit = 4,
        },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, hashes.getHash("tiger").?);

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("tiger").?, "2345", expected_digest[0..24]);
    var exp_buf: [64]u8 = undefined;
    const exp_hex = t.hashToHex(expected_digest[0..24], false, &exp_buf);

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}10 bytes{s}{s}\n", .{ path, t.FILE_INFO_COLUMN_SEPARATOR, t.FILE_INFO_COLUMN_SEPARATOR, exp_hex }),
        got,
    );
}

test "fileRun validates matching hash" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_validate_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("tiger").?, "hello", expected_digest[0..24]);
    var exp_hex_buf: [64]u8 = undefined;
    const expected_hex = t.hashToHex(expected_digest[0..24], false, &exp_hex_buf);

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{
            .hash = expected_hex,
        },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, hashes.getHash("tiger").?);

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}5 bytes{s}{s}\n", .{ path, t.FILE_INFO_COLUMN_SEPARATOR, t.FILE_INFO_COLUMN_SEPARATOR, t.VALID }),
        got,
    );
}

test "fileRun ignores invalid -m in checksum and sfv formats" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_ignore_m_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("crc32").?, "hello", expected_digest[0..4]);
    var exp_hex_buf: [8]u8 = undefined;
    const expected_hex = t.hashToHex(expected_digest[0..4], false, &exp_hex_buf);

    var checksum_buf: [256]u8 = undefined;
    var checksum_writer: std.Io.Writer = .fixed(&checksum_buf);
    var checksum_ctx: t.FileCtx = .{
        .opts = .{ .hash = "zz", .is_verify = true },
        .file_path = path,
    };
    var sfv_buf: [256]u8 = undefined;
    var sfv_writer: std.Io.Writer = .fixed(&sfv_buf);
    var sfv_ctx: t.FileCtx = .{
        .opts = .{ .hash = "zz", .result_in_sfv = true },
        .file_path = path,
    };
    const crc32 = hashes.getHash("crc32").?;

    // Act
    try fileRun(&checksum_ctx, .{ .io = io, .allocator = std.testing.allocator, .out = &checksum_writer }, crc32);
    try fileRun(&sfv_ctx, .{ .io = io, .allocator = std.testing.allocator, .out = &sfv_writer }, crc32);

    // Assert
    var want: [256]u8 = undefined;
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}{s}\n", .{ expected_hex, t.CHECKSUM_SEPARATOR, path }),
        std.Io.Writer.buffered(&checksum_writer),
    );
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}{s}\n", .{ path, t.SFV_SEPARATOR, expected_hex }),
        std.Io.Writer.buffered(&sfv_writer),
    );
}

test "fileRun -b does not reinterpret -m hex as Base64" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_validate_b64_flag_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("tiger").?, "hello", expected_digest[0..24]);
    var exp_hex_buf: [64]u8 = undefined;
    const expected_hex = t.hashToHex(expected_digest[0..24], false, &exp_hex_buf);

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{
            .hash = expected_hex,
            .is_base64 = true,
        },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, hashes.getHash("tiger").?);

    const got = std.Io.Writer.buffered(&writer);

    // Assert
    try std.testing.expect(std.mem.find(u8, got, t.VALID) != null);
    try std.testing.expect(std.mem.find(u8, got, t.INVALID) == null);
}

test "fileRun crc32 00000000 matches nonempty collision" {
    // Arrange
    const payload = "\x9d\x0a\xd9\x6d";
    const crc32 = hashes.getHash("crc32").?;
    var collision_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(crc32, payload, collision_digest[0..4]);
    var hex_buf: [8]u8 = undefined;
    const hex = t.hashToHex(collision_digest[0..4], false, &hex_buf);
    try std.testing.expectEqualStrings("00000000", hex);

    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_crc32_zero_collision_probe.bin";
    try writeTempFile(io, path, payload);
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{
            .hash = "00000000",
        },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, crc32);

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}4 bytes{s}{s}\n", .{ path, t.FILE_INFO_COLUMN_SEPARATOR, t.FILE_INFO_COLUMN_SEPARATOR, t.VALID }),
        got,
    );
}

test "fileRun rejects non-matching hash" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_invalidate_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    // Valid tiger hex length (48), but wrong digest.
    var fctx: t.FileCtx = .{
        .opts = .{
            .hash = "000000000000000000000000000000000000000000000000",
        },
        .file_path = path,
    };

    // Act
    try std.testing.expectError(error.ProcessingFailed, fileRun(&fctx, env, hashes.getHash("tiger").?));

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}5 bytes{s}{s}\n", .{ path, t.FILE_INFO_COLUMN_SEPARATOR, t.FILE_INFO_COLUMN_SEPARATOR, t.INVALID }),
        got,
    );
}

test "fileRun nonexistent file reports open error" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_missing_probe.txt";
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{ .opts = .{}, .file_path = path };

    // Act
    try std.testing.expectError(error.ProcessingFailed, fileRun(&fctx, env, hashes.getHash("tiger").?));

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}open error\n", .{ path, t.FILE_INFO_COLUMN_SEPARATOR }),
        got,
    );
}

test "fileRun -c checksum format is digest then path" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_checksum_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("tiger").?, "hello", expected_digest[0..24]);
    var exp_buf: [64]u8 = undefined;
    const exp_hex = t.hashToHex(expected_digest[0..24], false, &exp_buf);

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{ .is_verify = true },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, hashes.getHash("tiger").?);

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}{s}\n", .{ exp_hex, t.CHECKSUM_SEPARATOR, path }),
        got,
    );
}

test "fileRun --sfv prints basename and crc32" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_sfv_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("crc32").?, "hello", expected_digest[0..4]);
    var exp_buf: [64]u8 = undefined;
    const exp_hex = t.hashToHex(expected_digest[0..4], false, &exp_buf);

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{ .result_in_sfv = true },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, hashes.getHash("crc32").?);

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}{s}\n", .{ path, t.SFV_SEPARATOR, exp_hex }),
        got,
    );
}

test "fileRun --sfv keeps backslash in POSIX file name" {
    // A backslash is an ordinary file name byte on POSIX, not a separator.
    // The report writes that byte as `\\`.
    if (comptime builtin.target.os.tag == .windows) return error.SkipZigTest;

    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_sfv_back\\slash.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("crc32").?, "hello", expected_digest[0..4]);
    var exp_buf: [64]u8 = undefined;
    const exp_hex = t.hashToHex(expected_digest[0..4], false, &exp_buf);

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{ .result_in_sfv = true },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, hashes.getHash("crc32").?);

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "modes_sfv_back\\\\slash.txt{s}{s}\n", .{ t.SFV_SEPARATOR, exp_hex }),
        got,
    );
}

test "fileRun -c reports open error for missing file" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_verify_missing_probe.txt";
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{ .opts = .{ .is_verify = true }, .file_path = path };

    // Act
    try std.testing.expectError(error.ProcessingFailed, fileRun(&fctx, env, hashes.getHash("md5").?));

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}open error\n", .{ path, t.FILE_INFO_COLUMN_SEPARATOR }),
        got,
    );
}

test "fileRun --sfv reports open error for missing file" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_sfv_missing_probe.txt";
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{ .opts = .{ .result_in_sfv = true }, .file_path = path };

    // Act
    try std.testing.expectError(error.ProcessingFailed, fileRun(&fctx, env, hashes.getHash("crc32").?));

    const got = std.Io.Writer.buffered(&writer);
    var want: [256]u8 = undefined;

    // Assert
    try std.testing.expectEqualStrings(
        try std.mem.print(&want, "{s}{s}open error\n", .{ path, t.FILE_INFO_COLUMN_SEPARATOR }),
        got,
    );
}

test "fileRun -t keeps the digest tail after the time column" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_time_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var expected_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(hashes.getHash("tiger").?, "hello", expected_digest[0..24]);
    var exp_buf: [64]u8 = undefined;
    const exp_hex = t.hashToHex(expected_digest[0..24], false, &exp_buf);

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{ .show_time = true },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, hashes.getHash("tiger").?);

    // Elapsed time is nondeterministic: pin the head and the digest tail of
    // the 4-field line instead of the full string.
    var head_buf: [128]u8 = undefined;
    var tail_buf: [128]u8 = undefined;
    const head = try std.mem.print(&head_buf, "{s}{s}5 bytes{s}", .{ path, t.FILE_INFO_COLUMN_SEPARATOR, t.FILE_INFO_COLUMN_SEPARATOR });
    const tail = try std.mem.print(&tail_buf, "{s}{s}\n", .{ t.FILE_INFO_COLUMN_SEPARATOR, exp_hex });
    const got = std.Io.Writer.buffered(&writer);

    // Assert
    try std.testing.expect(std.mem.startsWith(u8, got, head));
    try std.testing.expect(std.mem.endsWith(u8, got, tail));
}

test "fileRun prints err for invalid -m" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_bad_search_hash_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{
            .hash = "not-a-hex-digest",
        },
        .file_path = path,
    };

    // Act
    try std.testing.expectError(error.ProcessingFailed, fileRun(&fctx, env, hashes.getHash("tiger").?));

    const got = std.Io.Writer.buffered(&writer);

    // Assert
    try std.testing.expect(std.mem.find(u8, got, "invalid search hash") != null);
    try std.testing.expect(std.mem.find(u8, got, t.INVALID) == null);
}

test "fileRun -o tees console output into save file" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_file_save_probe.txt";
    const save_path = "modes_file_save_out.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, save_path) catch {};

    var buf: [256]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{
            .save_result_path = save_path,
        },
        .file_path = path,
    };

    // Act
    try fileRun(&fctx, env, hashes.getHash("tiger").?);

    const console = std.Io.Writer.buffered(&writer);

    // Assert
    try std.testing.expect(console.len > 0);

    const saved = try std.Io.Dir.cwd().readFileAlloc(io, save_path, std.testing.allocator, .limited(4096));
    defer std.testing.allocator.free(saved);
    // Windows save path translates \n → \r\n; compare logical lines so the
    // tee contract holds on every OS.
    const saved_lf = try std.mem.replaceOwned(u8, std.testing.allocator, saved, "\r\n", "\n");
    defer std.testing.allocator.free(saved_lf);
    try std.testing.expectEqualStrings(console, saved_lf);
}

test "createFileDigest hashes a temp file" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_file_digest_probe.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    const tiger = hashes.getHash("tiger").?;
    var want: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(tiger, "hello", want[0..tiger.hash_length]);

    // Act
    const got = try createFileDigest(tiger, std.Io.Dir.cwd(), path, .{}, io);

    // Assert
    try std.testing.expectEqual(@as(u64, 5), got.file_size);
    try std.testing.expectEqual(tiger.hash_length, got.len);
    try std.testing.expectEqualSlices(u8, want[0..tiger.hash_length], got.slice());
}

test "createFileDigest hashes a file window" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_file_window_probe.txt";
    try writeTempFile(io, path, "0123456789");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    const tiger = hashes.getHash("tiger").?;
    var want: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(tiger, "2345", want[0..tiger.hash_length]);

    // Act
    const got = try createFileDigest(tiger, std.Io.Dir.cwd(), path, .{ .offset = 2, .limit = 4 }, io);

    // Assert
    try std.testing.expectEqual(@as(u64, 10), got.file_size);
    try std.testing.expectEqualSlices(u8, want[0..tiger.hash_length], got.slice());
}

test "createFileDigest empty file at offset 0" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_file_empty_digest_probe.txt";
    try writeTempFile(io, path, "");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    const tiger = hashes.getHash("tiger").?;
    var want: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(tiger, "", want[0..tiger.hash_length]);

    // Act
    const got = try createFileDigest(tiger, std.Io.Dir.cwd(), path, .{}, io);

    // Assert
    try std.testing.expectEqual(@as(u64, 0), got.file_size);
    try std.testing.expectEqualSlices(u8, want[0..tiger.hash_length], got.slice());
}

test "createFileDigest offset past EOF" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_file_eof_digest_probe.txt";
    try writeTempFile(io, path, "ab");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    // Act

    // Assert
    try std.testing.expectError(
        error.OffsetPastEof,
        createFileDigest(hashes.getHash("tiger").?, std.Io.Dir.cwd(), path, .{ .offset = 2 }, io),
    );
}

test "createFileDigest missing file" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_file_missing_digest_probe.txt";
    std.Io.Dir.cwd().deleteFile(io, path) catch {};

    // Act

    // Assert
    try std.testing.expectError(
        error.OpenFailed,
        createFileDigest(hashes.getHash("tiger").?, std.Io.Dir.cwd(), path, .{}, io),
    );
}

test "file functions resolve a path longer than PATH_MAX component-wise" {
    if (builtin.target.os.tag == .windows) return error.SkipZigTest;

    // Arrange: 253 nested 16-byte directories, payload.txt ("hello") at the bottom.
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = std.testing.allocator;
    const base = "modes_file_longpath_probe";
    const comp = "dddddddddddddddd";
    const perms = std.Io.Dir.Permissions.default_dir;
    std.Io.Dir.cwd().deleteTree(io, base) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, base) catch {};
    try std.Io.Dir.cwd().createDir(io, base, perms);
    var cur = try std.Io.Dir.cwd().openDir(io, base, .{});
    defer cur.close(io);
    for (0..253) |_| {
        try cur.createDir(io, comp, perms);
        const next = try cur.openDir(io, comp, .{});
        cur.close(io);
        cur = next;
    }
    var f = try cur.createFile(io, "payload.txt", .{});
    try f.writeStreamingAll(io, "hello");
    f.close(io);

    var full = std.Io.Writer.Allocating.init(gpa);
    defer full.deinit();
    try full.writer.writeAll(base);
    for (0..253) |_| try full.writer.print("/{s}", .{comp});
    try full.writer.writeAll("/payload.txt");
    const path = full.written();
    try std.testing.expect(path.len > std.Io.Dir.max_path_bytes);

    const tiger = hashes.getHash("tiger").?;
    var want: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(tiger, "hello", want[0..tiger.hash_length]);

    // Act
    const got = try createFileDigest(tiger, std.Io.Dir.cwd(), path, .{}, io);
    const kind = try pathKind(io, std.Io.Dir.cwd(), path);
    const size = try fileSize(io, std.Io.Dir.cwd(), path);

    // Assert
    try std.testing.expectEqualSlices(u8, want[0..tiger.hash_length], got.slice());
    try std.testing.expectEqual(std.Io.File.Kind.file, kind);
    try std.testing.expectEqual(@as(u64, 5), size);
}

/// Creates `rel` component by component. `rel` may exceed PATH_MAX.
fn writeDeepFile(io: std.Io, rel: []const u8, content: []const u8) !void {
    const perms = std.Io.Dir.Permissions.default_dir;
    var cur = std.Io.Dir.cwd();
    var owned: ?std.Io.Dir = null;
    defer if (owned) |d| d.close(io);
    var rest = rel;
    while (true) {
        const sep = std.mem.findScalar(u8, rest, '/');
        const comp = if (sep) |i| rest[0..i] else rest;
        const tail = if (sep) |i| rest[i + 1 ..] else "";
        if (comp.len == 0) {
            if (tail.len == 0) return error.FileNotFound;
            rest = tail;
            continue;
        }
        if (tail.len == 0) {
            var f = try cur.createFile(io, comp, .{});
            defer f.close(io);
            try f.writeStreamingAll(io, content);
            return;
        }
        cur.createDir(io, comp, perms) catch |err| switch (err) {
            error.PathAlreadyExists => {},
            else => return err,
        };
        const next = try cur.openDir(io, comp, .{});
        if (owned) |old| old.close(io);
        owned = next;
        cur = next;
        rest = tail;
    }
}

/// Deletes `rel` and then each parent directory that is empty afterwards.
fn removeDeepFile(io: std.Io, dir: std.Io.Dir, rel: []const u8) void {
    const sep = std.mem.findScalar(u8, rel, '/');
    const comp = if (sep) |i| rel[0..i] else rel;
    const tail = if (sep) |i| rel[i + 1 ..] else "";
    if (comp.len == 0) {
        if (tail.len > 0) removeDeepFile(io, dir, tail);
        return;
    }
    if (tail.len == 0) {
        dir.deleteFile(io, comp) catch {};
        return;
    }
    var child = dir.openDir(io, comp, .{}) catch return;
    defer child.close(io);
    removeDeepFile(io, child, tail);
    dir.deleteDir(io, comp) catch {};
}

test "file functions resolve an absolute path longer than PATH_MAX from the root" {
    if (builtin.target.os.tag == .windows) return error.SkipZigTest;

    // Arrange: the absolute file holds "right". The same path with the
    // leading '/' dropped, created relative to cwd, holds "wrong". A walk
    // that starts at cwd hashes "wrong".
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpa = std.testing.allocator;
    const base = "modes_file_longpath_abs";
    const comp = "dddddddddddddddd";
    std.Io.Dir.cwd().deleteTree(io, base) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, base) catch {};

    var rel_buf = std.Io.Writer.Allocating.init(gpa);
    defer rel_buf.deinit();
    try rel_buf.writer.writeAll(base);
    for (0..253) |_| try rel_buf.writer.print("/{s}", .{comp});
    try rel_buf.writer.writeAll("/payload.txt");
    const rel = rel_buf.written();
    try writeDeepFile(io, rel, "right");

    var cwd_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const cwd_len = try std.Io.Dir.cwd().realPath(io, &cwd_buf);
    const cwd = cwd_buf[0..cwd_len];
    var abs_buf = std.Io.Writer.Allocating.init(gpa);
    defer abs_buf.deinit();
    try abs_buf.writer.writeAll(cwd);
    if (cwd.len > 1) try abs_buf.writer.writeByte('/');
    try abs_buf.writer.writeAll(rel);
    const absolute = abs_buf.written();
    try std.testing.expect(absolute.len > 1 and absolute[0] == '/');
    const decoy = absolute[1..];
    if (std.mem.eql(u8, decoy, rel)) return error.SkipZigTest;
    defer removeDeepFile(io, std.Io.Dir.cwd(), decoy);
    try writeDeepFile(io, decoy, "wrong");
    try std.testing.expect(absolute.len > std.Io.Dir.max_path_bytes);

    const tiger = hashes.getHash("tiger").?;
    var want: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(tiger, "right", want[0..tiger.hash_length]);
    var decoy_digest: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(tiger, "wrong", decoy_digest[0..tiger.hash_length]);

    // Act
    const got = try createFileDigest(tiger, std.Io.Dir.cwd(), absolute, .{}, io);
    const kind = try pathKind(io, std.Io.Dir.cwd(), absolute);
    const size = try fileSize(io, std.Io.Dir.cwd(), absolute);

    // Assert
    try std.testing.expectEqualSlices(u8, want[0..tiger.hash_length], got.slice());
    try std.testing.expect(!std.mem.eql(u8, got.slice(), decoy_digest[0..tiger.hash_length]));
    try std.testing.expectEqual(std.Io.File.Kind.file, kind);
    try std.testing.expectEqual(@as(u64, 5), size);
}

test "checksum text mode keeps a leading star or space in the file name" {
    // Arrange: GNU *sum reads the byte after the digest as a mode marker.
    // Two spaces mean text mode, so the name starts at the next byte.
    const outcome = testHashed(null);
    const opts: t.FileOptions = .{ .low_case = true };
    var star_buf: [64]u8 = undefined;
    var star: std.Io.Writer = .fixed(&star_buf);
    var space_buf: [64]u8 = undefined;
    var space: std.Io.Writer = .fixed(&space_buf);

    // Act
    try writeOutcome(&star, "*foo", &outcome, .checksum, &opts);
    try writeOutcome(&space, " foo", &outcome, .checksum, &opts);

    // Assert
    try std.testing.expectEqualStrings("deadbeef  *foo\n", std.Io.Writer.buffered(&star));
    try std.testing.expectEqualStrings("deadbeef   foo\n", std.Io.Writer.buffered(&space));
}

fn renderOutcome(
    buf: []u8,
    outcome: FileOutcome,
    format: OutputFormat,
    opts: t.FileOptions,
) ![]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    try writeOutcome(&w, "dir/a.txt", &outcome, format, &opts);
    return std.Io.Writer.buffered(&w);
}

fn testHashed(matches: ?bool) FileOutcome {
    return .{ .hashed = .{
        .digest = .{ .bytes = [_]u8{ 0xde, 0xad, 0xbe, 0xef } ++ @as([t.MAX_DIGEST_SIZE - 4]u8, @splat(0)), .len = 4, .file_size = 3 },
        .matches = matches,
    } };
}

test "writeOutcome prints a failure in every format" {
    // Arrange
    const outcome: FileOutcome = .{ .failed = .open };
    var buf: [128]u8 = undefined;

    for (std.enums.values(OutputFormat)) |format| {
        // Act
        const got = try renderOutcome(&buf, outcome, format, .{});

        // Assert
        try std.testing.expectEqualStrings("dir/a.txt | open error\n", got);
    }
}

test "writeOutcome search prints matching files only" {
    // Arrange
    var buf: [128]u8 = undefined;

    // Act
    const hit = try std.testing.allocator.dupe(u8, try renderOutcome(&buf, testHashed(true), .search, .{}));
    defer std.testing.allocator.free(hit);
    const miss = try renderOutcome(&buf, testHashed(false), .search, .{});

    // Assert
    try std.testing.expectEqualStrings("dir/a.txt | 3 bytes\n", hit);
    try std.testing.expectEqualStrings("", miss);
}

test "writeOutcome listing ends with the -m verdict or the digest" {
    // Arrange
    var buf: [128]u8 = undefined;
    const opts: t.FileOptions = .{ .low_case = true };

    // Act
    const valid = try std.testing.allocator.dupe(u8, try renderOutcome(&buf, testHashed(true), .listing, opts));
    defer std.testing.allocator.free(valid);
    const invalid = try std.testing.allocator.dupe(u8, try renderOutcome(&buf, testHashed(false), .listing, opts));
    defer std.testing.allocator.free(invalid);
    const plain = try renderOutcome(&buf, testHashed(null), .listing, opts);

    // Assert
    try std.testing.expectEqualStrings("dir/a.txt | 3 bytes | File is valid\n", valid);
    try std.testing.expectEqualStrings("dir/a.txt | 3 bytes | File is invalid\n", invalid);
    try std.testing.expectEqualStrings("dir/a.txt | 3 bytes | deadbeef\n", plain);
}

test "writeOutcome sfv prints the base name and checksum puts the digest first" {
    // Arrange
    var buf: [128]u8 = undefined;
    const opts: t.FileOptions = .{ .low_case = true };

    // Act
    const sfv = try std.testing.allocator.dupe(u8, try renderOutcome(&buf, testHashed(null), .sfv, opts));
    defer std.testing.allocator.free(sfv);
    const checksum = try renderOutcome(&buf, testHashed(null), .checksum, opts);

    // Assert
    try std.testing.expectEqualStrings("a.txt    deadbeef\n", sfv);
    try std.testing.expectEqualStrings("deadbeef  dir/a.txt\n", checksum);
}

test "writeOutcome keeps a newline or bar inside the file name on one line" {
    // Arrange
    const outcome = testHashed(null);
    const opts: t.FileOptions = .{ .low_case = true };
    const path = "a\nb|c";

    // Act
    var listing_buf: [128]u8 = undefined;
    var listing: std.Io.Writer = .fixed(&listing_buf);
    try writeOutcome(&listing, path, &outcome, .listing, &opts);
    var checksum_buf: [128]u8 = undefined;
    var checksum: std.Io.Writer = .fixed(&checksum_buf);
    try writeOutcome(&checksum, path, &outcome, .checksum, &opts);
    var sfv_buf: [128]u8 = undefined;
    var sfv: std.Io.Writer = .fixed(&sfv_buf);
    try writeOutcome(&sfv, path, &outcome, .sfv, &opts);

    // Assert
    try std.testing.expectEqualStrings("a\\nb\\|c | 3 bytes | deadbeef\n", std.Io.Writer.buffered(&listing));
    try std.testing.expectEqualStrings("\\deadbeef  a\\nb|c\n", std.Io.Writer.buffered(&checksum));
    try std.testing.expectEqualStrings("a\\nb|c    deadbeef\n", std.Io.Writer.buffered(&sfv));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, std.Io.Writer.buffered(&listing), "\n"));
}

test "writeOutcome checksum marks an escaped backslash in GNU format" {
    // Arrange
    const outcome = testHashed(null);
    const opts: t.FileOptions = .{ .low_case = true };
    var buf: [128]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buf);

    // Act
    try writeOutcome(&out, "a\\b", &outcome, .checksum, &opts);

    // Assert
    const expected = if (comptime builtin.target.os.tag == .windows)
        "deadbeef  a\\b\n"
    else
        "\\deadbeef  a\\\\b\n";
    try std.testing.expectEqualStrings(expected, std.Io.Writer.buffered(&out));
}

test "OutputFormat.fromOptions prefers sfv over checksum" {
    // Arrange
    const both: t.FileOptions = .{ .result_in_sfv = true, .is_verify = true };
    const verify: t.FileOptions = .{ .is_verify = true };

    // Act
    const from_both = OutputFormat.fromOptions(&both);
    const from_verify = OutputFormat.fromOptions(&verify);

    // Assert
    try std.testing.expectEqual(OutputFormat.sfv, from_both);
    try std.testing.expectEqual(OutputFormat.checksum, from_verify);
}

test "fileRun -o into a missing directory reports the reason and fails" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const path = "modes_file_save_fail_probe.txt";
    const save_path = "modes_file_save_fail_missing_dir/out.txt";
    try writeTempFile(io, path, "hello");
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};

    var buf: [512]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const env: t.RunEnv = .{
        .io = io,
        .allocator = std.testing.allocator,
        .out = &writer,
    };
    var fctx: t.FileCtx = .{
        .opts = .{ .save_result_path = save_path },
        .file_path = path,
    };

    // Act
    const result = fileRun(&fctx, env, hashes.getHash("tiger").?);

    // Assert
    try std.testing.expectError(error.ProcessingFailed, result);
    const got = std.Io.Writer.buffered(&writer);
    try std.testing.expect(std.mem.find(u8, got, "5 bytes") != null);
    try std.testing.expect(std.mem.endsWith(
        u8,
        got,
        "Error opening file: " ++ save_path ++ " Error message: FileNotFound\n",
    ));
}

/// Linux FIFO fed by a writer thread, so `createFileDigest` sees a pipe:
/// stat size 0 and no positional reads.
const TestFifo = struct {
    path: [:0]const u8,
    payload: []const u8,
    thread: std.Thread = undefined,

    fn start(self: *TestFifo) !void {
        const linux = std.os.linux;
        std.Io.Dir.cwd().deleteFile(std.Io.Threaded.global_single_threaded.io(), self.path) catch {};
        if (linux.errno(linux.mknod(self.path, linux.S.IFIFO | 0o600, 0)) != .SUCCESS) return error.SkipZigTest;
        self.thread = try std.Thread.spawn(.{}, feed, .{self});
    }

    /// Opening for write blocks until the reader opens the FIFO.
    fn feed(self: *TestFifo) void {
        const linux = std.os.linux;
        const rc = linux.open(self.path, .{ .ACCMODE = .WRONLY }, 0);
        if (linux.errno(rc) != .SUCCESS) return;
        const fd: i32 = @intCast(rc);
        defer _ = linux.close(fd);
        // Short or failed writes surface as a digest mismatch in the test.
        _ = linux.write(fd, self.payload.ptr, self.payload.len);
    }

    fn finish(self: *TestFifo) void {
        self.thread.join();
        std.Io.Dir.cwd().deleteFile(std.Io.Threaded.global_single_threaded.io(), self.path) catch {};
    }
};

test "createFileDigest hashes a pipe until EOF" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;

    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const tiger = hashes.getHash("tiger").?;
    var fifo: TestFifo = .{ .path = "modes_file_fifo_probe", .payload = "hello from a pipe" };
    try fifo.start();
    defer fifo.finish();

    // Act
    const got = try createFileDigest(tiger, std.Io.Dir.cwd(), fifo.path, .{}, io);

    // Assert
    var want: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(tiger, fifo.payload, want[0..tiger.hash_length]);
    try std.testing.expectEqualSlices(u8, want[0..tiger.hash_length], got.slice());
    try std.testing.expectEqual(@as(u64, fifo.payload.len), got.file_size);
}

test "createFileDigest hashes a pipe window" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;

    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const tiger = hashes.getHash("tiger").?;
    var fifo: TestFifo = .{ .path = "modes_file_fifo_window_probe", .payload = "0123456789" };
    try fifo.start();
    defer fifo.finish();

    // Act
    const got = try createFileDigest(tiger, std.Io.Dir.cwd(), fifo.path, .{ .offset = 2, .limit = 4 }, io);

    // Assert
    var want: [t.MAX_DIGEST_SIZE]u8 align(8) = std.mem.zeroes([t.MAX_DIGEST_SIZE]u8);
    hashes.compute(tiger, "2345", want[0..tiger.hash_length]);
    try std.testing.expectEqualSlices(u8, want[0..tiger.hash_length], got.slice());
}

test "createFileDigest pipe offset past EOF" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;

    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    var fifo: TestFifo = .{ .path = "modes_file_fifo_eof_probe", .payload = "ab" };
    try fifo.start();
    defer fifo.finish();

    // Act
    const result = createFileDigest(hashes.getHash("tiger").?, std.Io.Dir.cwd(), fifo.path, .{ .offset = 2 }, io);

    // Assert
    try std.testing.expectError(error.OffsetPastEof, result);
}

test "createFileDigest reports bytes read as size for a limited unsized device" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;

    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const tiger = hashes.getHash("tiger").?;

    // Act
    const got = try createFileDigest(tiger, std.Io.Dir.cwd(), "/dev/zero", .{ .limit = 100 }, io);

    // Assert
    try std.testing.expectEqual(@as(u64, 100), got.file_size);
}

test "fileSize counts procfs bytes that stat reports as 0" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;

    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();

    // Act
    const size = try fileSize(io, std.Io.Dir.cwd(), "/proc/self/status");
    const kind = try pathKind(io, std.Io.Dir.cwd(), "/proc/self/status");

    // Assert
    try std.testing.expect(size > 0);
    try std.testing.expectEqual(std.Io.File.Kind.file, kind);
}

test "pathKind reports a directory and a missing path" {
    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();

    // Act
    const dir_kind = try pathKind(io, std.Io.Dir.cwd(), ".");
    const missing = pathKind(io, std.Io.Dir.cwd(), "modes_file_missing_probe.txt");

    // Assert
    try std.testing.expectEqual(std.Io.File.Kind.directory, dir_kind);
    try std.testing.expectError(error.OpenFailed, missing);
}

test "pathKind and fileSize reject paths with embedded NUL" {
    // Arrange
    const io = std.testing.io;
    const path = ".\x00ignored";

    // Act
    const kind = pathKind(io, std.Io.Dir.cwd(), path);
    const size = fileSize(io, std.Io.Dir.cwd(), path);

    // Assert
    try std.testing.expectError(error.OpenFailed, kind);
    try std.testing.expectError(error.OpenFailed, size);
}

test "pathKind and fileSize do not block on a FIFO" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;

    // Arrange
    const io = std.Io.Threaded.global_single_threaded.io();
    const fifo_path = "modes_file_probe_fifo";
    const rc = std.os.linux.mknodat(std.posix.AT.FDCWD, fifo_path, std.posix.S.IFIFO | 0o600, 0);
    try std.testing.expectEqual(std.posix.E.SUCCESS, std.posix.errno(rc));
    defer std.Io.Dir.cwd().deleteFile(io, fifo_path) catch {};

    // Act
    const kind = try pathKind(io, std.Io.Dir.cwd(), fifo_path);
    const size = try fileSize(io, std.Io.Dir.cwd(), fifo_path);

    // Assert
    try std.testing.expectEqual(std.Io.File.Kind.named_pipe, kind);
    try std.testing.expectEqual(@as(u64, 0), size);
}

test "fileRun refuses to save over input or its links" {
    // Arrange
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    const path = "modes_save_input_protected.txt";
    const hard_path = "modes_save_input_hard.txt";
    const sym_path = "modes_save_input_sym.txt";
    try writeTempFile(io, path, "keep this input");
    defer cwd.deleteFile(io, path) catch {};
    if (builtin.target.os.tag == .windows) {
        // Zig 0.17 does not implement Dir.hardLink on Windows.
        const windows = std.os.windows;
        const api = struct {
            extern "kernel32" fn CreateHardLinkW([*:0]const u16, [*:0]const u16, ?*anyopaque) callconv(.winapi) windows.BOOL;
        };
        try std.testing.expect(api.CreateHardLinkW(
            std.unicode.utf8ToUtf16LeStringLiteral(hard_path),
            std.unicode.utf8ToUtf16LeStringLiteral(path),
            null,
        ) != .FALSE);
    } else {
        try cwd.hardLink(path, cwd, hard_path, io, .{});
    }
    defer cwd.deleteFile(io, hard_path) catch {};
    const has_symlink = blk: {
        cwd.symLink(io, path, sym_path, .{}) catch |err| switch (err) {
            error.AccessDenied, error.PermissionDenied => break :blk false,
            else => return err,
        };
        break :blk true;
    };
    defer if (has_symlink) cwd.deleteFile(io, sym_path) catch {};
    const paths: []const []const u8 = if (has_symlink) &.{ path, hard_path, sym_path } else &.{ path, hard_path };

    for (paths) |save_path| {
        var buf: [512]u8 = undefined;
        var writer: std.Io.Writer = .fixed(&buf);
        const env: t.RunEnv = .{ .io = io, .allocator = std.testing.allocator, .out = &writer };
        var ctx: t.FileCtx = .{ .file_path = path, .opts = .{ .save_result_path = save_path } };

        // Act
        const result = fileRun(&ctx, env, hashes.getHash("tiger").?);

        // Assert
        try std.testing.expectError(error.ProcessingFailed, result);
        const content = try cwd.readFileAlloc(io, path, std.testing.allocator, .limited(128));
        defer std.testing.allocator.free(content);
        try std.testing.expectEqualStrings("keep this input", content);
        try std.testing.expect(std.mem.find(u8, std.Io.Writer.buffered(&writer), "output is an input file") != null);
    }
}
