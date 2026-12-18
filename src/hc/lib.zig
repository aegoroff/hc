const std = @import("std");
const builtin = @import("builtin");

/// Device, inode, and Linux mount id of an open descriptor.
pub const file_id = @import("file_id.zig");

test {
    _ = file_id;
}

/// Set Windows console input/output code page to UTF-8 so digests and paths
/// print correctly. No-op on non-Windows.
pub fn setupConsoleUtf8() void {
    if (comptime builtin.target.os.tag != .windows) return;
    const kernel32 = struct {
        extern "kernel32" fn SetConsoleOutputCP(wCodePageID: u32) callconv(.winapi) i32;
        extern "kernel32" fn SetConsoleCP(wCodePageID: u32) callconv(.winapi) i32;
    };
    _ = kernel32.SetConsoleOutputCP(65001);
    _ = kernel32.SetConsoleCP(65001);
}

/// Architecture suffix for copyright / help banners (`hc` and `l2h`).
pub fn archSuffix() []const u8 {
    return switch (builtin.target.cpu.arch) {
        .x86_64 => "x64",
        .aarch64 => "arm64",
        .x86 => "x86",
        else => "native",
    };
}

/// Application version from `-Dversion=` / build options (shared by `hc` and `l2h`).
pub fn productVersion() []const u8 {
    return @import("build_options").version;
}

pub const COPYRIGHT_NOTICE = "Copyright (C) 2009-2026 Alexander Egorov. All rights reserved.";

/// `"<name> <version> <arch>\nCopyright …"` — yazap app description for `hc` / `l2h`.
pub fn productBanner(comptime app_name: []const u8) []const u8 {
    return comptime app_name ++ " " ++ productVersion() ++ " " ++ archSuffix() ++ "\n" ++ COPYRIGHT_NOTICE;
}

/// Prints `"\n" ++ banner ++ "\n\n"`.
pub fn printProductBanner(out: *std.Io.Writer, app_name: []const u8) !void {
    try out.print("\n{s} {s} {s}\n{s}\n\n", .{
        app_name,
        productVersion(),
        archSuffix(),
        COPYRIGHT_NOTICE,
    });
}

pub const BINARY_THOUSAND: u64 = 1024;

/// Brute-force alphabet when no dictionary is given (`hc hash`, l2h `Hash.dict`).
pub const DEFAULT_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

pub const SizeUnit = enum(u8) {
    bytes = 0,
    kbytes = 1,
    mbytes = 2,
    gbytes = 3,
    tbytes = 4,
    pbytes = 5,
    ebytes = 6,

    /// Display suffix used by `formatSize`.
    pub fn suffix(self: SizeUnit) []const u8 {
        return switch (self) {
            .bytes => "bytes",
            .kbytes => "Kb",
            .mbytes => "Mb",
            .gbytes => "Gb",
            .tbytes => "Tb",
            .pbytes => "Pb",
            .ebytes => "Eb",
        };
    }
};

pub const FileSize = struct {
    unit: SizeUnit = .bytes,
    size: f64 = 0.0,
    size_in_bytes: u64 = 0,
};

pub const Time = struct {
    years: u32 = 0,
    days: u32 = 0,
    hours: u32 = 0,
    minutes: u32 = 0,
    seconds: f64 = 0.0,
    total_seconds: f64 = 0.0,
    /// The value does not fit `years`; `formatTime` prints it as a lower bound.
    saturated: bool = false,
};

pub fn normalizeSize(size: u64) FileSize {
    if (size == 0) return .{};
    // Clamp to the last unit so the tag stays valid for any BINARY_THOUSAND:
    // an out-of-range @fromBackingInt is a panic in safe builds and UB in fast ones.
    const per_unit = comptime std.math.log2_int(u64, BINARY_THOUSAND);
    const ix: u8 = @min(std.math.log2_int(u64, size) / per_unit, @backingInt(SizeUnit.ebytes));
    const unit: SizeUnit = @fromBackingInt(@intCast(ix));
    return .{
        .unit = unit,
        .size_in_bytes = size,
        .size = if (unit == .bytes) 0 else @as(f64, @floatFromInt(size)) /
            std.math.pow(f64, @floatFromInt(BINARY_THOUSAND), @floatFromInt(ix)),
    };
}

pub fn normalizeTime(seconds: f64) Time {
    var result: Time = .{};
    result.total_seconds = seconds;
    const SECS_PER_YEAR: u64 = 31536000;
    // Long-password estimates (pow(dictlen, passmax) for -x 12+) can exceed
    // what the u32 years field holds, or overflow to +inf (-x 200). Report
    // those as saturated instead of clamping into fields that would then
    // disagree with each other. The bound (~1.35e17 s) is far below 2^63, so
    // @intFromFloat below cannot trap in Debug/ReleaseSafe or be UB in
    // ReleaseFast.
    const max_secs: f64 = @floatFromInt(@as(u64, std.math.maxInt(u32)) * SECS_PER_YEAR);
    if (seconds >= max_secs) {
        result.years = std.math.maxInt(u32);
        result.saturated = true;
        return result;
    }
    // Probe timing can be negative/NaN on a clock failure.
    if (!(seconds >= 0)) return result;
    const total_u: u64 = @intFromFloat(seconds);

    result.years = @intCast(@min(total_u / SECS_PER_YEAR, std.math.maxInt(u32)));
    result.days = @intCast((total_u % SECS_PER_YEAR) / 86400);
    result.hours = @intCast(((total_u % SECS_PER_YEAR) % 86400) / 3600);
    result.minutes = @intCast((total_u % 3600) / 60);
    const whole_secs: f64 = @floatFromInt((total_u % 3600) % 60);
    result.seconds = whole_secs + (seconds - @floor(seconds));
    return result;
}

pub fn formatSize(size: u64, w: *std.Io.Writer) !void {
    const n = normalizeSize(size);
    if (n.unit != .bytes) {
        try w.print("{d:.2} {s} ({d} {s})", .{ n.size, n.unit.suffix(), n.size_in_bytes, SizeUnit.bytes.suffix() });
    } else {
        try w.print("{d} {s}", .{ n.size_in_bytes, SizeUnit.bytes.suffix() });
    }
}

pub fn formatTime(time: Time, w: *std.Io.Writer) !void {
    if (time.saturated) return w.print("more than {d} years", .{time.years});
    // Emit from the first non-zero leading field onward; seconds always last.
    const leading = [_]struct { v: u32, unit: []const u8 }{
        .{ .v = time.years, .unit = "years" },
        .{ .v = time.days, .unit = "days" },
        .{ .v = time.hours, .unit = "hr" },
        .{ .v = time.minutes, .unit = "min" },
    };
    var start: usize = 0;
    while (start < leading.len and leading[start].v == 0) start += 1;
    for (leading[start..]) |f| try w.print("{d} {s} ", .{ f.v, f.unit });
    try w.print("{d:.3} sec", .{time.seconds});
}

// --- yazap argv / help workarounds (shared by hc and l2h) -------------------

/// True when `tok` is a negative decimal integer (e.g. "-10"). Tokens that
/// look like options ("--limit", "-l") are rejected.
pub fn isNegativeNumber(tok: []const u8) bool {
    if (tok.len < 2 or tok[0] != '-') return false;
    for (tok[1..]) |c| if (c < '0' or c > '9') return false;
    return true;
}

/// True when `tok` is a bare value-expecting option with no attached value
/// (e.g. `-s` / `--source`, but not `-s=x` or `-sx`).
pub fn isBareNamedOption(tok: []const u8, shorts: []const u8, longs: []const []const u8) bool {
    if (tok.len == 2 and tok[0] == '-') {
        for (shorts) |c| if (tok[1] == c) return true;
        return false;
    }
    if (std.mem.startsWith(u8, tok, "--") and std.mem.findScalar(u8, tok, '=') == null) {
        const name = tok[2..];
        for (longs) |n| if (std.mem.eql(u8, name, n)) return true;
        return false;
    }
    return false;
}

const EqualsSplit = union(enum) {
    keep,
    /// Do not hand this token to yazap: 3+ leading dashes, an empty name
    /// (`--=` / `-=`), or a short cluster whose attached value starts with `=`.
    reject,
    /// Index of the first `=` in a value option whose value starts with `=`.
    split: usize,
};

/// Yazap strips every leading `-` and splits an attached value on every `=`,
/// dropping empty pieces. `---opt==value` is therefore the same write as
/// `--opt=value`, and `---=` panics. `split` is the index of the separator
/// `=`; the value is the rest.
fn classifyEquals(tok: []const u8) EqualsSplit {
    if (tok.len < 2 or tok[0] != '-') return .keep;
    var dashes: usize = 0;
    while (dashes < tok.len and tok[dashes] == '-') dashes += 1;
    if (dashes >= 3) return .reject;
    const body_off: usize = if (dashes == 2) 2 else 1;
    if (body_off >= tok.len) return .keep;
    const body = tok[body_off..];
    const eq = std.mem.findScalar(u8, body, '=') orelse return .keep;
    if (eq == 0) return .reject;
    if (eq + 1 >= body.len or body[eq + 1] != '=') return .keep;
    // `-mo==report` could apply the value to either short option.
    if (body_off == 1 and eq != 1) return .reject;
    return .{ .split = body_off + eq };
}

/// Result of `separateEqualsValue`. `rejected` is a token yazap would misread.
pub const SeparatedArgv = struct {
    argv: []const [:0]const u8,
    rejected: ?[]const u8 = null,
};

/// Turns `--opt==value` into `--opt` `=value` for options `is_value_option`
/// accepts. Yazap then reads the value from the next argument and keeps the
/// leading `=`. Other tokens stay put. Returns the original slice when nothing
/// changes. `rejected` is set for `---opt`, `--=`, and `-mo==value`; `argv`
/// is then unchanged.
pub fn separateEqualsValue(
    gpa: std.mem.Allocator,
    argv: []const [:0]const u8,
    is_value_option: *const fn (opt: []const u8) bool,
) std.mem.Allocator.Error!SeparatedArgv {
    var extra: usize = 0;
    for (argv) |tok| {
        switch (classifyEquals(tok)) {
            .keep => {},
            .reject => return .{ .argv = argv, .rejected = tok },
            .split => |opt_len| if (is_value_option(tok[0..opt_len])) {
                extra += 1;
            },
        }
    }
    if (extra == 0) return .{ .argv = argv };

    const out = try gpa.alloc([:0]const u8, argv.len + extra);
    errdefer gpa.free(out);
    var oi: usize = 0;
    for (argv) |tok| {
        switch (classifyEquals(tok)) {
            .split => |opt_len| if (is_value_option(tok[0..opt_len])) {
                out[oi] = try gpa.dupeSentinel(u8, tok[0..opt_len], 0);
                oi += 1;
                out[oi] = tok[opt_len + 1 ..];
                oi += 1;
                continue;
            },
            else => {},
        }
        out[oi] = tok;
        oi += 1;
    }
    return .{ .argv = out };
}

/// Rewrites argv when `should_attach(opt, next)` is true into `-opt=next`.
/// Returns the original slice unchanged when no rewrite is needed.
/// Yazap skips empty argv tokens and treats leading `-` values as options.
pub fn normalizeArgv(
    gpa: std.mem.Allocator,
    argv: []const [:0]const u8,
    should_attach: *const fn (opt_tok: []const u8, next_tok: []const u8) bool,
) ![]const [:0]const u8 {
    var merged: usize = 0;
    {
        var i: usize = 0;
        while (i < argv.len) {
            if (i + 1 < argv.len and should_attach(argv[i], argv[i + 1])) {
                merged += 1;
                i += 2;
            } else i += 1;
        }
    }
    if (merged == 0) return argv;

    const out = try gpa.alloc([:0]const u8, argv.len - merged);
    errdefer gpa.free(out);

    var oi: usize = 0;
    var i: usize = 0;
    while (i < argv.len) {
        if (i + 1 < argv.len and should_attach(argv[i], argv[i + 1])) {
            out[oi] = try gpa.printSentinel("{s}={s}", .{ argv[i], argv[i + 1] }, 0);
            oi += 1;
            i += 2;
        } else {
            out[oi] = argv[i];
            oi += 1;
            i += 1;
        }
    }
    return out;
}

/// Point stderr at stdout for yazap help/diagnostics so pipes (`hc -h | less`)
/// see release-compatible output. On Windows Zig's `File.stderr()` reads the
/// PEB handle, so the redirect mutates that; elsewhere `dup2` remaps fd 2.
pub const YazapStdoutRedirect = struct {
    saved: if (builtin.target.os.tag == .windows) std.os.windows.HANDLE else std.posix.fd_t,

    pub fn begin() !YazapStdoutRedirect {
        if (builtin.target.os.tag == .windows) {
            const params = std.os.windows.peb().ProcessParameters;
            const saved = params.hStdError;
            params.hStdError = params.hStdOutput;
            return .{ .saved = saved };
        } else {
            const saved = std.c.dup(std.posix.STDERR_FILENO);
            if (saved < 0) return error.Unexpected;
            if (std.c.dup2(std.posix.STDOUT_FILENO, std.posix.STDERR_FILENO) < 0) {
                _ = std.c.close(saved);
                return error.Unexpected;
            }
            return .{ .saved = saved };
        }
    }

    pub fn restore(self: YazapStdoutRedirect) void {
        if (builtin.target.os.tag == .windows) {
            std.os.windows.peb().ProcessParameters.hStdError = self.saved;
        } else {
            _ = std.c.dup2(self.saved, std.posix.STDERR_FILENO);
            _ = std.c.close(self.saved);
        }
    }
};

/// Elapsed awake-clock time from `start` until now, as a display `Time`.
pub fn elapsedSince(io: std.Io, start: std.Io.Timestamp) Time {
    const finish = std.Io.Clock.awake.now(io);
    const ns = start.durationTo(finish).nanoseconds;
    const secs = @as(f64, @floatFromInt(@as(i128, ns))) / @as(f64, @floatFromInt(std.time.ns_per_s));
    return normalizeTime(secs);
}

/// Write `text` as one output field. On POSIX, `\` becomes `\\` so a real
/// newline and the two characters `\` and `n` stay distinct. Windows path
/// separators stay single. A newline becomes `\n` and a carriage return
/// becomes `\r`. When `escape_bar` is set, `|` becomes `\|` so an `hc` listing
/// column stays a column.
pub fn writeLineText(w: *std.Io.Writer, text: []const u8, escape_bar: bool) std.Io.Writer.Error!void {
    for (text) |c| switch (c) {
        '\\' => if (comptime builtin.target.os.tag == .windows) try w.writeByte('\\') else try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '|' => if (escape_bar) try w.writeAll("\\|") else try w.writeByte('|'),
        else => try w.writeByte(c),
    };
}

/// GNU checksum readers require a leading `\` when the file name is escaped.
pub fn writeChecksumMarker(w: *std.Io.Writer, path: []const u8) std.Io.Writer.Error!void {
    const escaped_chars = if (comptime builtin.target.os.tag == .windows) "\n\r" else "\\\n\r";
    if (std.mem.indexOfAny(u8, path, escaped_chars) != null) try w.writeByte('\\');
}

/// Inverse of the POSIX `writeLineText` encoding. `\|` is a bar; checksum
/// lines never emit that sequence because they leave `|` alone and double every `\`.
fn unescapeLineText(text: []const u8, buf: []u8) std.Io.Writer.Error![]u8 {
    var w: std.Io.Writer = .fixed(buf);
    var i: usize = 0;
    while (i < text.len) {
        if (text[i] == '\\' and i + 1 < text.len) {
            switch (text[i + 1]) {
                '\\' => try w.writeByte('\\'),
                'n' => try w.writeByte('\n'),
                'r' => try w.writeByte('\r'),
                '|' => try w.writeByte('|'),
                else => {
                    try w.writeByte('\\');
                    try w.writeByte(text[i + 1]);
                },
            }
            i += 2;
        } else {
            try w.writeByte(text[i]);
            i += 1;
        }
    }
    return std.Io.Writer.buffered(&w);
}

fn testValueOption(opt: []const u8) bool {
    return std.mem.eql(u8, opt, "--save") or std.mem.eql(u8, opt, "--source") or std.mem.eql(u8, opt, "-s") or std.mem.eql(u8, opt, "-o");
}

test "separateEqualsValue keeps a leading equals in the value" {
    // Arrange
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    // Act
    const doubled = try separateEqualsValue(gpa, &.{ "--save==report", "-s==abc", "--source===abc" }, testValueOption);
    const single = try separateEqualsValue(gpa, &.{"--save=report"}, testValueOption);
    const bare = try separateEqualsValue(gpa, &.{"--="}, testValueOption);

    // Assert
    try std.testing.expectEqual(@as(usize, 6), doubled.argv.len);
    try std.testing.expectEqualStrings("--save", doubled.argv[0]);
    try std.testing.expectEqualStrings("=report", doubled.argv[1]);
    try std.testing.expectEqualStrings("-s", doubled.argv[2]);
    try std.testing.expectEqualStrings("=abc", doubled.argv[3]);
    try std.testing.expectEqualStrings("--source", doubled.argv[4]);
    try std.testing.expectEqualStrings("==abc", doubled.argv[5]);
    try std.testing.expect(doubled.rejected == null);
    try std.testing.expectEqual(@as(usize, 1), single.argv.len);
    try std.testing.expectEqualStrings("--save=report", single.argv[0]);
    try std.testing.expectEqualStrings("--=", bare.rejected.?);
    const triple = try separateEqualsValue(gpa, &.{"---save==report"}, testValueOption);
    try std.testing.expectEqualStrings("---save==report", triple.rejected.?);
    const cluster = try separateEqualsValue(gpa, &.{"-mo==report"}, testValueOption);
    try std.testing.expectEqualStrings("-mo==report", cluster.rejected.?);
}

test "isBareNamedOption matches short and long forms" {
    // Arrange
    const shorts = [_]u8{ 'q', 'f' };
    const longs = [_][]const u8{ "query", "file" };

    // Act

    // Assert
    try std.testing.expect(isBareNamedOption("-q", &shorts, &longs));
    try std.testing.expect(isBareNamedOption("--query", &shorts, &longs));
    try std.testing.expect(!isBareNamedOption("-q=x", &shorts, &longs));
    try std.testing.expect(!isBareNamedOption("-qx", &shorts, &longs));
    try std.testing.expect(!isBareNamedOption("--query=x", &shorts, &longs));
    try std.testing.expect(!isBareNamedOption("-z", &shorts, &longs));
}

test "writeLineText keeps one field on one line" {
    // Arrange
    var buf: [64]u8 = undefined;
    var listing: std.Io.Writer = .fixed(&buf);

    // Act
    try writeLineText(&listing, "a\nb|c\\d", true);

    // Assert
    const expected = if (comptime builtin.target.os.tag == .windows)
        "a\\nb\\|c\\d"
    else
        "a\\nb\\|c\\\\d";
    try std.testing.expectEqualStrings(expected, std.Io.Writer.buffered(&listing));

    var checksum_buf: [32]u8 = undefined;
    var checksum: std.Io.Writer = .fixed(&checksum_buf);
    try writeLineText(&checksum, "a\nb|c", false);
    try std.testing.expectEqualStrings("a\\nb|c", std.Io.Writer.buffered(&checksum));
}

fn expectLineTextRoundTrip(name: []const u8, escape_bar: bool) !void {
    var encoded_buf: [64]u8 = undefined;
    var encoded: std.Io.Writer = .fixed(&encoded_buf);
    try writeLineText(&encoded, name, escape_bar);
    var decoded_buf: [64]u8 = undefined;
    const decoded = try unescapeLineText(std.Io.Writer.buffered(&encoded), &decoded_buf);
    try std.testing.expectEqualStrings(name, decoded);
}

test "writeLineText round-trip separates newline and bar names" {
    // Arrange
    const newline_name = "a\nb";
    const slash_n_name = "a\\nb";
    const bar_name = "a|b";
    const slash_bar_name = "a\\|b";

    // Act
    var newline_buf: [16]u8 = undefined;
    var slash_n_buf: [16]u8 = undefined;
    var bar_buf: [16]u8 = undefined;
    var slash_bar_buf: [16]u8 = undefined;
    var newline_w: std.Io.Writer = .fixed(&newline_buf);
    var slash_n_w: std.Io.Writer = .fixed(&slash_n_buf);
    var bar_w: std.Io.Writer = .fixed(&bar_buf);
    var slash_bar_w: std.Io.Writer = .fixed(&slash_bar_buf);
    try writeLineText(&newline_w, newline_name, false);
    try writeLineText(&slash_n_w, slash_n_name, false);
    try writeLineText(&bar_w, bar_name, true);
    try writeLineText(&slash_bar_w, slash_bar_name, true);

    // Assert
    const newline_out = std.Io.Writer.buffered(&newline_w);
    const slash_n_out = std.Io.Writer.buffered(&slash_n_w);
    const bar_out = std.Io.Writer.buffered(&bar_w);
    const slash_bar_out = std.Io.Writer.buffered(&slash_bar_w);
    const slash_n_expected = if (comptime builtin.target.os.tag == .windows) "a\\nb" else "a\\\\nb";
    const slash_bar_expected = if (comptime builtin.target.os.tag == .windows) "a\\\\|b" else "a\\\\\\|b";
    try std.testing.expectEqualStrings("a\\nb", newline_out);
    try std.testing.expectEqualStrings(slash_n_expected, slash_n_out);
    try std.testing.expectEqualStrings("a\\|b", bar_out);
    try std.testing.expectEqualStrings(slash_bar_expected, slash_bar_out);
    try expectLineTextRoundTrip(newline_name, false);
    if (comptime builtin.target.os.tag != .windows) try expectLineTextRoundTrip(slash_n_name, false);
    try expectLineTextRoundTrip(bar_name, true);
    try expectLineTextRoundTrip(slash_bar_name, true);
    try expectLineTextRoundTrip("a\rb", false);
    if (comptime builtin.target.os.tag != .windows) try expectLineTextRoundTrip("a\\rb", false);
}

test "normalizeSize bytes" {
    // Arrange

    // Act
    const s = normalizeSize(512);

    // Assert
    try std.testing.expectEqual(SizeUnit.bytes, s.unit);
    try std.testing.expectEqual(@as(u64, 512), s.size_in_bytes);
}

test "normalizeSize Kb" {
    // Arrange

    // Act
    const s = normalizeSize(2048);

    // Assert
    try std.testing.expectEqual(SizeUnit.kbytes, s.unit);
    try std.testing.expectEqual(@as(f64, 2.0), s.size);
}

test "normalizeSize Mb" {
    // Arrange

    // Act
    const s = normalizeSize(5 * 1024 * 1024);

    // Assert
    try std.testing.expectEqual(SizeUnit.mbytes, s.unit);
    try std.testing.expectEqual(@as(f64, 5.0), s.size);
}

test "formatSize small" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatSize(512, &writer);

    // Assert
    try std.testing.expectEqualStrings("512 bytes", std.Io.Writer.buffered(&writer));
}

test "formatSize big" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatSize(1572864, &writer);

    // Assert
    try std.testing.expectEqualStrings("1.50 Mb (1572864 bytes)", std.Io.Writer.buffered(&writer));
}

test "SizeToString KBytesBoundary" {
    // Arrange
    var buf: [128]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatSize(1024, &writer);

    // Assert
    try std.testing.expectEqualStrings("1.00 Kb (1024 bytes)", std.Io.Writer.buffered(&writer));
}

test "SizeToString KBytes" {
    // Arrange
    var buf: [128]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatSize(BINARY_THOUSAND * 2 + 10, &writer);

    // Assert
    try std.testing.expectEqualStrings("2.01 Kb (2058 bytes)", std.Io.Writer.buffered(&writer));
}

test "SizeToString BytesZero" {
    // Arrange
    var buf: [128]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatSize(0, &writer);

    // Assert
    try std.testing.expectEqualStrings("0 bytes", std.Io.Writer.buffered(&writer));
}

test "SizeToString Bytes" {
    // Arrange
    var buf: [128]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatSize(20, &writer);

    // Assert
    try std.testing.expectEqualStrings("20 bytes", std.Io.Writer.buffered(&writer));
}

test "SizeToString MaxValue" {
    // Arrange
    var buf: [128]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatSize(std.math.maxInt(u64), &writer);

    // Assert
    try std.testing.expectEqualStrings("16.00 Eb (18446744073709551615 bytes)", std.Io.Writer.buffered(&writer));
}

test "formatTime seconds only" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const t = normalizeTime(3.5);

    // Act
    try formatTime(t, &writer);

    // Assert
    try std.testing.expectEqualStrings("3.500 sec", std.Io.Writer.buffered(&writer));
}

test "formatTime with minutes" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const t = normalizeTime(125.0);

    // Act
    try formatTime(t, &writer);

    // Assert
    try std.testing.expectEqualStrings("2 min 5.000 sec", std.Io.Writer.buffered(&writer));
}

test "ToStringTime BigValueYears" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatTime(normalizeTime(50000001.0), &writer);

    // Assert
    try std.testing.expectEqualStrings("1 years 213 days 16 hr 53 min 21.000 sec", std.Io.Writer.buffered(&writer));
}

test "normalizeTime does not trap on overflow estimates" {
    // Arrange
    // pow(dictlen, passmax) for -x 12+ exceeds maxInt(u64); previously this
    // trapped @intFromFloat in Debug/ReleaseSafe. It must clamp instead.
    const huge = @as(f64, 3.0e21);

    // Act
    const t = normalizeTime(huge);

    // Assert
    try std.testing.expect(t.years >= 100_000_000); // the u32 years field saturates
    try std.testing.expect(t.days < 366);
}

test "normalizeTime clamps +inf like a huge estimate; NaN and negative are zero" {
    // Arrange
    // pow(dictlen, passmax) overflows f64 to +inf for long passwords (-x 200);
    // that is the largest estimate, not an instant one.

    // Act
    const inf = normalizeTime(std.math.inf(f64));
    const huge = normalizeTime(3.0e21);
    const nan = normalizeTime(std.math.nan(f64));
    const neg = normalizeTime(-100.0);

    // Assert
    try std.testing.expect(inf.saturated);
    try std.testing.expect(huge.saturated);
    try std.testing.expectEqual(huge.years, inf.years);
    try std.testing.expectEqual(huge.days, inf.days);
    try std.testing.expect(!nan.saturated);
    try std.testing.expectEqual(@as(u32, 0), nan.years);
    try std.testing.expectEqual(@as(f64, 0), nan.seconds);
    try std.testing.expectEqual(@as(u32, 0), neg.years);
}

test "normalizeTime saturates only past the u32 years range" {
    // Arrange
    const secs_per_year: f64 = 31536000;
    const max_years: f64 = @floatFromInt(std.math.maxInt(u32));

    // Act
    const below = normalizeTime((max_years - 1) * secs_per_year);
    const above = normalizeTime((max_years + 1) * secs_per_year);

    // Assert
    try std.testing.expect(!below.saturated);
    try std.testing.expectEqual(@as(u32, std.math.maxInt(u32) - 1), below.years);
    try std.testing.expectEqual(@as(u32, 0), below.days);
    try std.testing.expect(above.saturated);
    try std.testing.expectEqual(@as(u32, 0), above.days);
}

test "formatTime prints a saturated time as a lower bound" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatTime(normalizeTime(std.math.inf(f64)), &writer);

    // Assert
    try std.testing.expectEqualStrings("more than 4294967295 years", std.Io.Writer.buffered(&writer));
}

test "ToStringTime BigValue" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatTime(normalizeTime(500001.0), &writer);

    // Assert
    try std.testing.expectEqualStrings("5 days 18 hr 53 min 21.000 sec", std.Io.Writer.buffered(&writer));
}

test "ToStringTime Hours" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatTime(normalizeTime(7000.0), &writer);

    // Assert
    try std.testing.expectEqualStrings("1 hr 56 min 40.000 sec", std.Io.Writer.buffered(&writer));
}

test "ToStringTime Minutes" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);
    const time: f64 = 200.0;
    const result = normalizeTime(time);

    // Act
    try formatTime(result, &writer);

    // Assert
    try std.testing.expectEqualStrings("3 min 20.000 sec", std.Io.Writer.buffered(&writer));
    try std.testing.expectEqual(time, result.total_seconds);
}

test "ToStringTime Seconds" {
    // Arrange
    var buf: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buf);

    // Act
    try formatTime(normalizeTime(20.0), &writer);

    // Assert
    try std.testing.expectEqualStrings("20.000 sec", std.Io.Writer.buffered(&writer));
}

test "elapsedSince advances on this host" {
    // Arrange
    const io = std.testing.io;
    const t0 = std.Io.Clock.awake.now(io);
    // Busy-wait until the monotonic clock moves (avoids std.Io sleep).
    while (t0.durationTo(std.Io.Clock.awake.now(io)).nanoseconds < std.time.ns_per_ms) {}

    // Act
    const elapsed = elapsedSince(io, t0);

    // Assert
    try std.testing.expect(elapsed.total_seconds > 0);
}
