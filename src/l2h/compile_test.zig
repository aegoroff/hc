const std = @import("std");
const builtin = @import("builtin");
const c = @import("c");
const state = @import("state.zig");
const front = @import("frontend.zig");
const compile = @import("compile.zig");
const diag = @import("diag.zig");
const expr = @import("expr.zig");
const test_stderr = @import("test_stderr.zig");

var out_buf: [4096]u8 = undefined;
var out_writer: std.Io.Writer = undefined;

/// Stash `diag.report` return for this module's assertions (not production state).
var run_err_buf: [768]u8 = undefined;
var run_err_len: usize = 0;
var run_span: expr.Span = .{};

/// Result storage for the whole test binary: runQuery hands out stable copies
/// so an earlier result stays valid after later runs overwrite the shared
/// out/err scratch buffers above. Page-backed and never reset — freeing would
/// force deinit plumbing through every test for no bug-detection gain.
var result_arena: ?std.heap.ArenaAllocator = null;

fn resultAlloc() std.mem.Allocator {
    if (result_arena == null) result_arena = .init(std.heap.page_allocator);
    return result_arena.?.allocator();
}

fn setup() void {
    state.gpa = std.testing.allocator;
    state.script_alloc = std.testing.allocator;
    state.io = std.testing.io;
    out_writer = .fixed(&out_buf);
    state.out = &out_writer;
}

fn noteReported(r: diag.Reported) void {
    const n = @min(r.message.len, run_err_buf.len);
    @memcpy(run_err_buf[0..n], r.message[0..n]);
    run_err_len = n;
    run_span = r.span;
}

const RunResult = struct {
    out: []const u8,
    err: []const u8,
};

fn runQuery(query: []const u8) !RunResult {
    return runQueryMode(query, false);
}

/// Like `runQuery`, but parse and compile only (`l2h -n`).
fn runSyntaxCheck(query: []const u8) !RunResult {
    return runQueryMode(query, true);
}

fn runQueryMode(query: []const u8, syntax_check: bool) !RunResult {
    setup();
    state.source_name = "<query>";
    state.source_text = query;
    state.had_error = false;
    state.syntax_check = syntax_check;
    defer state.syntax_check = false;
    diag.clearLast();
    // Capture parse-time reports too (frontend_test asserts them via the same
    // hook); runtime reports keep flowing through the AST callback as well.
    diag.setOnReported(noteReported);
    defer diag.setOnReported(null);
    run_err_len = 0;
    run_span = .{};
    out_writer = .fixed(&out_buf);

    const saved_stderr = test_stderr.mute();
    defer if (saved_stderr >= 0) test_stderr.restore(saved_stderr);

    const Callback = struct {
        fn cb(ast: ?*c.fend_node_t) callconv(.c) void {
            if (front.handleQueryAst(ast)) |r| noteReported(r);
        }
    };

    front.fend_translation_unit_init(Callback.cb);
    defer front.fend_translation_unit_cleanup();

    _ = try front.parseQuery(query);
    const alloc = resultAlloc();
    return .{
        .out = try alloc.dupe(u8, std.Io.Writer.buffered(&out_writer)),
        .err = try alloc.dupe(u8, run_err_buf[0..run_err_len]),
    };
}

fn tmpQueryPath(gpa: std.mem.Allocator, tmp: anytype) ![]u8 {
    return try gpa.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
}

/// Join under `tmpQueryPath` with `/` so the result is safe inside l2h `'…'` literals
/// (Windows `path.join` would insert `\`, which is now an escape introducer).
fn tmpFileQueryPath(gpa: std.mem.Allocator, dir_path: []const u8, name: []const u8) ![]u8 {
    return try gpa.print("{s}/{s}", .{ dir_path, name });
}

test "compile+run from string keeps a digest flag" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\from string y in s.md5
        \\where y == '900150983CD24FB0D6963F7D28E17F72'
        \\select y;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("900150983cd24fb0d6963f7d28e17f72\n", got.out);
}

test "compile+run where/select query string" {
    // Arrange
    const query = "from string s in 'abc' where s.size > 0 select s.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("900150983cd24fb0d6963f7d28e17f72\n", got.out);
}

test "compile+run multiple top-level queries" {
    // Arrange
    const query =
        \\from string s in '123' select s.sha1;
        \\from string t in 'abc' select t.md5;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(
        \\40bd001563085fc35165329ea1ff5c5ecbdbbeef
        \\900150983cd24fb0d6963f7d28e17f72
        \\
    ,
        got.out,
    );
}

test "compile+run script into shared across statements" {
    // Arrange
    const query =
        \\from string s in 'abc' select s.md5 into h;
        \\from string t in 'xyz' where t.md5 != h select t;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("xyz\n", got.out);
}

test "compile+run rebind into the same name keeps the latest value" {
    // Arrange
    const query =
        \\from string s in 'one' select s into x;
        \\from string s in 'two' select s into x;
        \\from string t in 'q' select x;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("two\n", got.out);
}

test "compile+run script into does not print" {
    // Arrange
    const query = "from string s in 'abc' select s.md5 into h;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("", got.out);
}

test "compile+run script group into shared across statements" {
    // Arrange
    const query =
        \\from string s in 'abc' group s by s.size into g;
        \\from string t in 'x' select g.key;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("3\n", got.out);
}

test "compile+run select continuation reads script binding" {
    // Arrange
    const query =
        \\from string s in 'abc' select s into saved;
        \\from string s in 'x' select s into x select saved;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run group continuation reads script binding" {
    // Arrange
    const query =
        \\from string s in 'abc' select s into saved;
        \\from string s in 'x' group s by s.size into g select saved;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run multiple queries reuse range id" {
    // Arrange
    const query =
        \\from string s in '123' select s.sha1;
        \\from string s in 'abc' select s.md5;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(
        \\40bd001563085fc35165329ea1ff5c5ecbdbbeef
        \\900150983cd24fb0d6963f7d28e17f72
        \\
    ,
        got.out,
    );
}

test "compile+run local range shadows script env without clobbering it" {
    // Arrange
    const query =
        \\from string s in 'abc' select s.md5 into h;
        \\from string h in 'xyz' select h;
        \\from string t in 'q' select h;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(
        \\xyz
        \\900150983cd24fb0d6963f7d28e17f72
        \\
    ,
        got.out,
    );
}

test "compile+run from range same as script source uses script then shadows" {
    // Arrange
    const query =
        \\from string s in 'abc' select s.md5 into h;
        \\from string h in h select h;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("900150983cd24fb0d6963f7d28e17f72\n", got.out);
}

test "compile+run let shadows script env name" {
    // Arrange
    const query =
        \\from string s in 'abc' select s.md5 into h;
        \\from string t in 'x' let h = t select h;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("x\n", got.out);
}

test "compile+run let/into query string" {
    // Arrange
    const query = "from string s in 'abc' let d = s.md5 select d into h select h;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("900150983cd24fb0d6963f7d28e17f72\n", got.out);
}

test "compile+run join/orderby query string" {
    // Arrange
    const query =
        \\from string a in 'bb'
        \\join string b in 'a' on a.size equals b.size
        \\into g
        \\from string x in g
        \\orderby x.size descending
        \\select x;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.out);
}

test "compile+run join restores outer bindings for every match" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b", .data = "b" });
    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);
    const query = try std.testing.allocator.print(
        \\from dir d in '{s}'
        \\from string a in 'abc'
        \\join file b in d on 1 equals 1
        \\let a = a.md5
        \\select a;
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(
        \\900150983cd24fb0d6963f7d28e17f72
        \\900150983cd24fb0d6963f7d28e17f72
        \\
    , got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run regex where query string" {
    // Arrange
    const query = "from string s in 'abc123' where s ~ '[0-9]+' select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("abc123\n", got.out);
}

test "compile+run regex empty match keeps empty string" {
    // Arrange
    const anchors = "from string s in '' where s ~ '^$' select s.size;";
    const star = "from string s in '' where s ~ 'a*' select s.size;";
    const star_on_text = "from string s in 'abc' where s ~ 'x*' select s;";

    // Act
    const got_anchors = try runQuery(anchors);
    const got_star = try runQuery(star);
    const got_text = try runQuery(star_on_text);

    // Assert
    try std.testing.expectEqualStrings("", got_anchors.err);
    try std.testing.expectEqualStrings("0\n", got_anchors.out);
    try std.testing.expectEqualStrings("", got_star.err);
    try std.testing.expectEqualStrings("0\n", got_star.out);
    try std.testing.expectEqualStrings("", got_text.err);
    try std.testing.expectEqualStrings("abc\n", got_text.out);
}

test "compile+run not-match operator keeps non-matching rows" {
    // Arrange
    const keep = "from string s in 'abc' where s !~ '[0-9]+' select s;";
    const drop = "from string s in 'abc123' where s !~ '[0-9]+' select s;";

    // Act
    const got_keep = try runQuery(keep);
    const got_drop = try runQuery(drop);

    // Assert
    try std.testing.expectEqualStrings("", got_keep.err);
    try std.testing.expectEqualStrings("abc\n", got_keep.out);
    try std.testing.expectEqualStrings("", got_drop.err);
    try std.testing.expectEqualStrings("", got_drop.out);
}

test "compile+run boolean operators and parentheses" {
    // Arrange
    const both =
        \\from string s in 'abc'
        \\where (s.size == 2 || s.size == 3) && !(s ~ 'x') select s;
    ;
    const neither =
        \\from string s in 'abc'
        \\where (s.size == 2 || s.size == 4) || !(s ~ '[a-c]') select s;
    ;

    // Act
    const got_both = try runQuery(both);
    const got_neither = try runQuery(neither);

    // Assert
    try std.testing.expectEqualStrings("", got_both.err);
    try std.testing.expectEqualStrings("abc\n", got_both.out);
    try std.testing.expectEqualStrings("", got_neither.err);
    try std.testing.expectEqualStrings("", got_neither.out);
}

test "compile+run && and || skip hashing the discarded operand" {
    // Arrange
    const and_skip =
        \\from string s in b'\xDE\xAD\xBE\xEF'
        \\where false && s.ntlm == '00000000000000000000000000000000'
        \\select s.size;
    ;
    const or_skip =
        \\from string s in b'\xDE\xAD\xBE\xEF'
        \\where true || s.ntlm == '00000000000000000000000000000000'
        \\select s.size;
    ;

    // Act
    const got_and = try runQuery(and_skip);
    const got_or = try runQuery(or_skip);

    // Assert
    try std.testing.expectEqualStrings("", got_and.err);
    try std.testing.expectEqualStrings("", got_and.out);
    try std.testing.expectEqualStrings("", got_or.err);
    try std.testing.expectEqualStrings("4\n", got_or.out);
}

test "compile+run dir from file orderby skips symlink" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "bb.txt", .data = "bb" });
    // Creating symlinks on Windows needs Developer Mode or SeCreateSymbolicLinkPrivilege.
    tmp.dir.symLink(state.io, "a.txt", "link.txt", .{}) catch |err| switch (err) {
        error.PermissionDenied => return error.SkipZigTest,
        else => return err,
    };

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d orderby f.size select f.size;",
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("1\n2\n", got.out);
}

test "compile+run from file string path follows symlink to regular file" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "abc" });
    // Creating symlinks on Windows needs Developer Mode or SeCreateSymbolicLinkPrivilege.
    tmp.dir.symLink(state.io, "a.txt", "link.txt", .{}) catch |err| switch (err) {
        error.PermissionDenied => return error.SkipZigTest,
        else => return err,
    };

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const link_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "link.txt");
    defer std.testing.allocator.free(link_path);

    const query = try std.testing.allocator.print(
        "from file f in '{s}' select {{ path = f.path, size = f.size, md5 = f.md5 }};",
        .{link_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    const expect = try std.testing.allocator.print(
        "{s}\n3\n900150983cd24fb0d6963f7d28e17f72\n",
        .{link_path},
    );
    defer std.testing.allocator.free(expect);
    try std.testing.expectEqualStrings(expect, got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run orderby descending by file size" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "bb.txt", .data = "bb" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d orderby f.size descending select f.size;",
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("2\n1\n", got.out);
}

test "compile+run orderby ascending over string sequence" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "bb", .data = "bb" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const a_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "a" });
    defer std.testing.allocator.free(a_path);
    const bb_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "bb" });
    defer std.testing.allocator.free(bb_path);

    const query = try std.testing.allocator.print(
        \\from string s in from dir d in '{s}' from file f in d select f.path
        \\orderby s.size
        \\select s;
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    const expect = try std.testing.allocator.print(
        "{s}\n{s}\n",
        .{ a_path, bb_path },
    );
    defer std.testing.allocator.free(expect);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(expect, got.out);
}

test "compile+run orderby descending over string sequence" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "bb", .data = "bb" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const a_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "a" });
    defer std.testing.allocator.free(a_path);
    const bb_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "bb" });
    defer std.testing.allocator.free(bb_path);

    const query = try std.testing.allocator.print(
        \\from string s in from dir d in '{s}' from file f in d select f.path
        \\orderby s.size descending
        \\select s;
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    const expect = try std.testing.allocator.print(
        "{s}\n{s}\n",
        .{ bb_path, a_path },
    );
    defer std.testing.allocator.free(expect);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(expect, got.out);
}

test "compile+run group by over string sequence" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b", .data = "b" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "cc", .data = "cc" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const a_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "a" });
    defer std.testing.allocator.free(a_path);
    const b_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "b" });
    defer std.testing.allocator.free(b_path);
    const cc_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "cc" });
    defer std.testing.allocator.free(cc_path);

    const query = try std.testing.allocator.print(
        \\from string s in from dir d in '{s}' from file f in d orderby f.path select f.path
        \\group s by s.size into g
        \\from string x in g.items
        \\select {{ key = g.key, item = x }};
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    const key1 = a_path.len;
    const key2 = cc_path.len;
    const expect = try std.testing.allocator.print(
        "{d}\n{s}\n{d}\n{s}\n{d}\n{s}\n",
        .{ key1, a_path, key1, b_path, key2, cc_path },
    );
    defer std.testing.allocator.free(expect);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(expect, got.out);
}

test "compile+run group by into over string sequence" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "bb", .data = "bb" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const a_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "a" });
    defer std.testing.allocator.free(a_path);
    const bb_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "bb" });
    defer std.testing.allocator.free(bb_path);

    const query = try std.testing.allocator.print(
        \\from string s in from dir d in '{s}' from file f in d orderby f.path select f.path
        \\group s by s.size into g
        \\select g.key;
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    const expect = try std.testing.allocator.print(
        "{d}\n{d}\n",
        .{ a_path.len, bb_path.len },
    );
    defer std.testing.allocator.free(expect);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(expect, got.out);
}

test "compile+run group by into over directory" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b.txt", .data = "b" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "cc.txt", .data = "cc" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        \\from dir d in '{s}'
        \\from file f in d
        \\orderby f.path
        \\group f by f.size into g
        \\select g.key;
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("1\n2\n", got.out);
}

test "compile+run terminal group by over directory" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b.txt", .data = "b" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "cc.txt", .data = "cc" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        \\from dir d in '{s}' from file f in d orderby f.path
        \\group f by f.size into g
        \\from file x in g.items
        \\select {{ key = g.key, path = x.path }};
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    const a_txt = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "a.txt" });
    defer std.testing.allocator.free(a_txt);
    const b_txt = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "b.txt" });
    defer std.testing.allocator.free(b_txt);
    const cc_txt = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "cc.txt" });
    defer std.testing.allocator.free(cc_txt);

    const expect = try std.testing.allocator.print(
        "1\n{s}\n1\n{s}\n2\n{s}\n",
        .{ a_txt, b_txt, cc_txt },
    );
    defer std.testing.allocator.free(expect);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(expect, got.out);
}

test "compile+run join into over file sources" {
    // Arrange
    var outer = std.testing.tmpDir(.{});
    defer outer.cleanup();
    var inner = std.testing.tmpDir(.{});
    defer inner.cleanup();

    try outer.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });
    try outer.dir.writeFile(state.io, .{ .sub_path = "bb.txt", .data = "bb" });
    try inner.dir.writeFile(state.io, .{ .sub_path = "x.txt", .data = "x" });
    try inner.dir.writeFile(state.io, .{ .sub_path = "yy.txt", .data = "yy" });
    try inner.dir.writeFile(state.io, .{ .sub_path = "z.txt", .data = "z" });

    const outer_path = try tmpQueryPath(std.testing.allocator, outer);
    defer std.testing.allocator.free(outer_path);
    const inner_path = try tmpQueryPath(std.testing.allocator, inner);
    defer std.testing.allocator.free(inner_path);

    const query = try std.testing.allocator.print(
        \\from dir od in '{s}'
        \\from file of in od
        \\orderby of.path
        \\from dir id in '{s}'
        \\join file jf in id on of.size equals jf.size into g
        \\from file mf in g
        \\select mf.size;
    ,
        .{ outer_path, inner_path },
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("1\n1\n2\n", got.out);
}

test "compile+run join keeps outer row valid across a downstream nested from" {
    // Arrange
    var outer = std.testing.tmpDir(.{});
    defer outer.cleanup();
    var inner = std.testing.tmpDir(.{});
    defer inner.cleanup();

    const long_name = "outer_file_with_a_rather_long_name.txt";
    try outer.dir.writeFile(state.io, .{ .sub_path = long_name, .data = "a" });
    try inner.dir.writeFile(state.io, .{ .sub_path = "x1", .data = "x" });
    try inner.dir.writeFile(state.io, .{ .sub_path = "x2", .data = "x" });
    try inner.dir.writeFile(state.io, .{ .sub_path = "x3", .data = "x" });

    const outer_path = try tmpQueryPath(std.testing.allocator, outer);
    defer std.testing.allocator.free(outer_path);
    const inner_path = try tmpQueryPath(std.testing.allocator, inner);
    defer std.testing.allocator.free(inner_path);

    // Every outer row matches three inners; the nested dir walk after the
    // join resets the row arena between those matches.
    const query = try std.testing.allocator.print(
        \\from dir x in '{s}' from file y in x select y.name into names;
        \\from dir d in '{s}' from file f in d
        \\join string s in names on 'k' equals 'k'
        \\from dir e in '{s}' from file g in e
        \\select f.name;
    ,
        .{ inner_path, outer_path, inner_path },
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    var expect: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer expect.deinit();
    for (0..9) |_| try expect.writer.writeAll(long_name ++ "\n");
    try std.testing.expectEqualStrings(expect.written(), got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "syntax check accepts later query using script into binding" {
    // Arrange
    const query =
        \\from string s in 'abc' select s.md5 into h;
        \\from string t in 'xyz' where t.md5 != h select t;
    ;

    // Act
    const got = try runSyntaxCheck(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("", got.out);
    try std.testing.expect(!state.had_error);
}

test "syntax check binds script name from group into and continuation tail" {
    // Arrange
    const query =
        \\from string s in 'abc' group s by s.size into g select g.key into k;
        \\from string t in 'xyz' select k;
    ;

    // Act
    const got = try runSyntaxCheck(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(!state.had_error);
}

test "syntax check still rejects an undefined script name" {
    // Arrange
    const query = "from string t in 'xyz' select nope;";

    // Act
    const got = try runSyntaxCheck(query);

    // Assert
    try std.testing.expect(got.err.len > 0);
    try std.testing.expect(state.had_error);
}

test "compile+run invalid property reports runtime error" {
    // Arrange
    const query = "from string s in 'abc' select s.nope;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run non-UTF-8 string payload hash reports payload error" {
    // Arrange
    const query = "from string s in b'\\xDE\\xAD\\xBE\\xEF' select s.ntlm;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("string payload is not valid UTF-8 for this algorithm", got.err);
}

test "runQuery results stay valid across subsequent runs" {
    // Arrange
    const first = try runQuery("from string s in 'ab' select s.size;");

    // Act
    const second = try runQuery("from string s in 'x' select s.nope;");

    // Assert
    try std.testing.expectEqualStrings("2\n", first.out);
    try std.testing.expectEqualStrings("", first.err);
    try std.testing.expectEqualStrings("", second.out);
    try std.testing.expectEqualStrings("invalid property for this value type", second.err);
}

test "compile+run integer literal overflow reports range error" {
    // Arrange
    const cases = [_][]const u8{
        "from string s in 'a' select 99999999999999999999999;",
        "from string s in 'a' select -99999999999999999999999;",
        "from file f in 'x' where f.size > 18446744073709551616 select f.path;",
    };

    for (cases) |q| {
        // Act
        const got = try runQuery(q);

        // Assert
        try std.testing.expectEqualStrings("integer literal out of range", got.err);
    }
}

test "compile+run integer literal i64 boundaries parse exactly" {
    // Arrange
    const cases = [_]struct { q: []const u8, want: []const u8 }{
        .{ .q = "from string s in 'a' select 9223372036854775807;", .want = "9223372036854775807\n" },
        .{ .q = "from string s in 'a' select -9223372036854775808;", .want = "-9223372036854775808\n" },
    };

    for (cases) |tc| {
        // Act
        const got = try runQuery(tc.q);

        // Assert
        try std.testing.expectEqualStrings("", got.err);
        try std.testing.expectEqualStrings(tc.want, got.out);
    }
}

test "compile+run hyphenated hash property names" {
    // Arrange
    const cases = [_]struct { q: []const u8, want: []const u8 }{
        .{
            .q = "from string s in 'abc' select s.sha-3-224;",
            .want = "e642824c3f8cf24ad09234ee7d3c766fc9a3a5168d0c94ad73b46fdf\n",
        },
        .{
            .q = "from string s in 'abc' select s.crc64-xz;",
            .want = "2cd8094a1a277627\n",
        },
        .{
            .q = "from string s in 'abc' select s.sha-3k-256;",
            .want = "4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45\n",
        },
    };

    for (cases) |tc| {
        // Act
        const got = try runQuery(tc.q);

        // Assert
        try std.testing.expectEqualStrings("", got.err);
        try std.testing.expectEqualStrings(tc.want, got.out);
    }
}

test "compile+run hyphenated hash-check method" {
    // Arrange
    const query =
        "from string s in 'abc' select s.sha-3-224('e642824c3f8cf24ad09234ee7d3c766fc9a3a5168d0c94ad73b46fdf');";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("true\n", got.out);
}

test "compile+run unknown hyphenated property is not a syntax error" {
    // Arrange
    const query = "from string s in 'abc' select s.foo-bar;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run negative literal beside hyphenated property" {
    // Arrange
    const query = "from string s in 'abc' where s.size > -1 select s.sha-3-224;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(
        "e642824c3f8cf24ad09234ee7d3c766fc9a3a5168d0c94ad73b46fdf\n",
        got.out,
    );
}

test "compile+run non-UTF-8 payload hash-check reports payload error" {
    // Arrange
    const query = "from string s in b'\\xFF' where s.ntlm('00000000000000000000000000000000') select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("string payload is not valid UTF-8 for this algorithm", got.err);
}

test "compile+run undefined select name reports undefined name" {
    // Arrange
    const query = "from string s in 'abc' select missing;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("undefined name", got.err);
}

test "compile+run nested query undefined name stays UndefinedName" {
    // Arrange
    const query = "from string s in 'abc' where from string t in missing select t select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("undefined name", got.err);
}

fn md5ChainQuery(gpa: std.mem.Allocator, n: usize) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.appendSlice(gpa, "from string s in 'x' select s");
    for (0..n) |_| try buf.appendSlice(gpa, ".md5");
    try buf.append(gpa, ';');
    return try buf.toOwnedSlice(gpa);
}

test "compile+run postfix chain at MAX_EXPR_DEPTH succeeds" {
    // Arrange
    // Grammar wraps the identifier in a unary node that is dropped from the IR.
    // That wrapper must not consume the depth budget, or a chain of exactly
    // MAX_EXPR_DEPTH postfix ops fails at the leaf.
    const gpa = std.testing.allocator;
    const query = try md5ChainQuery(gpa, compile.MAX_EXPR_DEPTH);
    defer gpa.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(got.out.len > 0);
}

test "compile+run deep postfix chain reports expression nesting too deep" {
    // Arrange
    // A long left-recursive `.md5` chain builds a deep Expr tree. Left recursion
    // never trips the parser's YYMAXDEPTH and MAX_QUERY_DEPTH counts only nested
    // queries, so without a compile-time expression-depth guard this overflowed
    // the stack (SIGSEGV). It must now fail cleanly instead.
    const gpa = std.testing.allocator;
    const query = try md5ChainQuery(gpa, compile.MAX_EXPR_DEPTH + 1);
    defer gpa.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("expression nesting too deep", got.err);
}

test "compile+run long clause list" {
    // Arrange
    const gpa = std.testing.allocator;
    var query: std.ArrayList(u8) = .empty;
    defer query.deinit(gpa);
    try query.appendSlice(gpa, "from string s in 'x'");
    for (0..100_000) |_| try query.appendSlice(gpa, " let a = s");
    try query.appendSlice(gpa, " select s;");

    // Act
    const got = try runQuery(query.items);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("x\n", got.out);
}

test "plain hex-looking strings compare case-sensitively" {
    // Arrange
    const query = "from string s in 'ab' where s == 'AB' select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "NUL source fails before executing a valid prefix in both modes" {
    // Arrange
    const query = "from string s in 'must not print' select s;\x00invalid tail";

    for ([_]bool{ false, true }) |syntax_check| {
        // Act
        const got = try runQueryMode(query, syntax_check);

        // Assert
        try std.testing.expectEqualStrings("", got.out);
        try std.testing.expectEqualStrings(
            "NUL byte in query source; use \\x00 in a byte string instead",
            got.err,
        );
    }
}

test "compile+run hex escapes hash as binary payload" {
    // Arrange
    const query = "from string s in b\"\\x00\\x01\\x02\" select s.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("b95f67f61ebb03619622d798f45fc2d3\n", got.out);
}

test "compile+run hex escapes size is byte count" {
    // Arrange
    const query = "from string s in b'\\xDE\\xAD\\xBE\\xEF' select s.size;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("4\n", got.out);
}

test "compile+run invalid byte-string escape reports error" {
    // Arrange
    const query = "from string s in b\"\\xZZ\" select s.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid string escape sequence", got.err);
}

test "compile+run plain string keeps backslash path text" {
    // Arrange
    const query = "from string s in 'c:\\Windows' select s.size;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("10\n", got.out); // c:\Windows
}

test "hash property equals uppercase digest literal case-insensitively" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\where s.md5 == '900150983CD24FB0D6963F7D28E17F72'
        \\select s;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "invalid property span points at property expression" {
    // Arrange
    const query = "from string s in 'abc' select s.nope;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
    // `s.nope` starts after "from string s in 'abc' select " (cols 31–36 inclusive)
    try std.testing.expectEqual(@as(c_int, 1), run_span.first_line);
    try std.testing.expectEqual(@as(c_int, 31), run_span.first_column);
    try std.testing.expectEqual(@as(c_int, 36), run_span.last_column);
}

test "undefined name span is the identifier only" {
    // Arrange
    const query = "from dir a in '/home/egr' from file f in a select d;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("undefined name", got.err);
    try std.testing.expectEqual(@as(c_int, 1), run_span.first_line);
    try std.testing.expectEqual(@as(c_int, 51), run_span.first_column);
    try std.testing.expectEqual(@as(c_int, 51), run_span.last_column);
}

test "undefined name span on continuation line does not include leading space" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\select missing;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("undefined name", got.err);
    try std.testing.expectEqual(@as(c_int, 2), run_span.first_line);
    try std.testing.expectEqual(@as(c_int, 8), run_span.first_column);
    try std.testing.expectEqual(@as(c_int, 14), run_span.last_column);
}

test "compile+run from file in string variable opens as path" {
    // Arrange
    const query = "from string d in 'abc' from file f in d select f.size;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(
        "I/O failure (missing path or unreadable file/directory): abc",
        got.err,
    );
}

test "compile+run select into continuation rejects outer name" {
    // Arrange
    const query = "from string s in 'abc' select s.md5 into h select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("undefined name", got.err);
}

test "compile+run missing file reports io failure" {
    // Arrange
    const query = "from file f in '/definitely-missing-l2h-test-path' select f.size;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(
        "I/O failure (missing path or unreadable file/directory): /definitely-missing-l2h-test-path",
        got.err,
    );
    // Path literal in `from file f in '…'`
    try std.testing.expectEqual(@as(c_int, 1), run_span.first_line);
    try std.testing.expectEqual(@as(c_int, 16), run_span.first_column);
}

test "compile+run file.path projects bound path" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "x.txt", .data = "x" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "x.txt");
    defer std.testing.allocator.free(file_path);

    const query = try std.testing.allocator.print(
        "from file f in '{s}' select f.path;",
        .{file_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    const expect = try std.testing.allocator.print("{s}\n", .{file_path});
    defer std.testing.allocator.free(expect);
    try std.testing.expectEqualStrings(expect, got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run file.name projects basename only" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "x.txt", .data = "x" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "x.txt");
    defer std.testing.allocator.free(file_path);

    const query = try std.testing.allocator.print(
        "from file f in '{s}' select f.name;",
        .{file_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("x.txt\n", got.out);
}

test "compile+run file.name keeps backslash in POSIX file name" {
    // A backslash is an ordinary file name byte on POSIX, not a separator.
    // The sink writes that byte as `\\`.
    if (comptime builtin.target.os.tag == .windows) return error.SkipZigTest;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a\\b.txt", .data = "x" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d select f.name;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("a\\\\b.txt\n", got.out);
}

test "compile+run from string escapes a newline in a POSIX file name" {
    if (comptime builtin.target.os.tag == .windows) return error.SkipZigTest;

    // Arrange
    setup();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a\nb.txt", .data = "x" });
    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d from string n in f.name select n;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("a\\nb.txt\n", got.out);
}

test "compile+run file sfv and checksum ignore declaration order" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "x.txt", .data = "x" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "x.txt");
    defer std.testing.allocator.free(file_path);

    // md5("x") = 9dd4e461268c8034f5c8564e155c67a6
    const sfv_q = try std.testing.allocator.print(
        "from file f in '{s}' let o = {{ f.md5, f.name }} select o.sfv();",
        .{file_path},
    );
    defer std.testing.allocator.free(sfv_q);

    // Act
    const sfv = try runQuery(sfv_q);

    // Assert
    try std.testing.expectEqualStrings("", sfv.err);
    try std.testing.expectEqualStrings("x.txt    9dd4e461268c8034f5c8564e155c67a6\n", sfv.out);

    const sum_q = try std.testing.allocator.print(
        "from file f in '{s}' let o = {{ f.path, f.md5 }} select o.checksum();",
        .{file_path},
    );
    defer std.testing.allocator.free(sum_q);
    const sum = try runQuery(sum_q);
    try std.testing.expectEqualStrings("", sum.err);
    const expect_sum = try std.testing.allocator.print(
        "9dd4e461268c8034f5c8564e155c67a6  {s}\n",
        .{file_path},
    );
    defer std.testing.allocator.free(expect_sum);
    try std.testing.expectEqualStrings(expect_sum, sum.out);
}

test "compile+run record literal method call without let" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "x.txt", .data = "x" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "x.txt");
    defer std.testing.allocator.free(file_path);

    const sfv_q = try std.testing.allocator.print(
        "from file f in '{s}' select {{ f.md5, f.name }}.sfv();",
        .{file_path},
    );
    defer std.testing.allocator.free(sfv_q);

    // Act
    const sfv = try runQuery(sfv_q);

    // Assert
    try std.testing.expectEqualStrings("", sfv.err);
    try std.testing.expectEqualStrings("x.txt    9dd4e461268c8034f5c8564e155c67a6\n", sfv.out);

    const sum_q = try std.testing.allocator.print(
        "from file f in '{s}' select {{ f.path, f.md5 }}.checksum();",
        .{file_path},
    );
    defer std.testing.allocator.free(sum_q);
    const sum = try runQuery(sum_q);
    try std.testing.expectEqualStrings("", sum.err);
    const expect_sum = try std.testing.allocator.print(
        "9dd4e461268c8034f5c8564e155c67a6  {s}\n",
        .{file_path},
    );
    defer std.testing.allocator.free(expect_sum);
    try std.testing.expectEqualStrings(expect_sum, sum.out);
}

test "compile+run file limit and offset window hashes like hc" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "part.txt", .data = "0123456789" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "part.txt");
    defer std.testing.allocator.free(file_path);

    const query = try std.testing.allocator.print(
        "from file f in '{s}' select f.offset(2).limit(4).md5;",
        .{file_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("81b073de9370ea873f548e31b8adc081\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run file window via let does not mutate original" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "part.txt", .data = "0123456789" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "part.txt");
    defer std.testing.allocator.free(file_path);

    const query = try std.testing.allocator.print(
        \\from file f in '{s}'
        \\let w = f.offset(2).limit(4)
        \\where w.md5 == '81b073de9370ea873f548e31b8adc081'
        \\select {{ wm = w.md5, fs = f.size, fm = f.md5 }}.json();
    ,
        .{file_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(
        "{\"wm\":\"81b073de9370ea873f548e31b8adc081\",\"fs\":10,\"fm\":\"781e5e245d69b566979b86e28d23f2c7\"}\n",
        got.out,
    );
}

test "compile+run string.limit is invalid property" {
    // Arrange
    const query = "from string s in 'abc' where s.limit == 1 select s.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run string.offset method is invalid receiver" {
    // Arrange

    // Act
    const got = try runQuery("from string s in 'abc' select s.offset(1).md5;");

    // Assert
    try std.testing.expectEqualStrings("invalid method receiver", got.err);
}

test "compile+run file.offset arity errors" {
    // Arrange

    // Act
    const got0 = try runQuery("from file f in 'x' select f.offset().md5;");

    // Assert
    try std.testing.expectEqualStrings("wrong number of method arguments", got0.err);
    const got2 = try runQuery("from file f in 'x' select f.offset(1, 2).md5;");
    try std.testing.expectEqualStrings("wrong number of method arguments", got2.err);
}

test "compile+run file.offset(true) is type mismatch" {
    // Arrange

    // Act
    const got = try runQuery("from file f in 'x' select f.offset(true).md5;");

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run file window property reads after method" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "part.txt", .data = "0123456789" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "part.txt");
    defer std.testing.allocator.free(file_path);

    const query = try std.testing.allocator.print(
        \\from file f in '{s}'
        \\let w = f.limit(4)
        \\select {{ fo = f.offset, fl = f.limit, wo = w.offset, wl = w.limit }}.json();
    ,
        .{file_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(
        "{\"fo\":0,\"fl\":9223372036854775807,\"wo\":0,\"wl\":4}\n",
        got.out,
    );
}

test "compile+run dir.path projects bound path" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' select d.path;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    const expect = try std.testing.allocator.print("{s}\n", .{dir_path});
    defer std.testing.allocator.free(expect);
    try std.testing.expectEqualStrings(expect, got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run dir.tree() walks nested files" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "top.txt", .data = "t" });
    try tmp.dir.createDir(state.io, "sub", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "sub/nested.txt", .data = "nn" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const flat_q = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d orderby f.size select f.size;",
        .{dir_path},
    );
    defer std.testing.allocator.free(flat_q);

    const deep_q = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree() orderby f.size select f.size;",
        .{dir_path},
    );
    defer std.testing.allocator.free(deep_q);

    // Act
    const flat = try runQuery(flat_q);
    const deep = try runQuery(deep_q);

    // Assert
    try std.testing.expectEqualStrings("1\n", flat.out);
    try std.testing.expectEqualStrings("", flat.err);
    try std.testing.expectEqualStrings("1\n2\n", deep.out);
    try std.testing.expectEqualStrings("", deep.err);
}

/// 253 nested 16-byte directories under `root`, with a.txt ("hello") and
/// b.txt ("world") at the bottom: full paths exceed PATH_MAX while every
/// component stays reachable through a parent handle. POSIX only.
fn makeDeepTmpTree(root: std.Io.Dir, io: std.Io) !void {
    const comp = "dddddddddddddddd";
    const perms = std.Io.Dir.Permissions.default_dir;
    try root.createDir(io, comp, perms);
    var cur = try root.openDir(io, comp, .{});
    defer cur.close(io);
    for (1..253) |_| {
        try cur.createDir(io, comp, perms);
        const next = try cur.openDir(io, comp, .{});
        cur.close(io);
        cur = next;
    }
    try cur.writeFile(io, .{ .sub_path = "a.txt", .data = "hello" });
    try cur.writeFile(io, .{ .sub_path = "b.txt", .data = "world" });
}

test "compile+run dir.tree() hashes files beyond PATH_MAX" {
    if (comptime builtin.target.os.tag == .windows) return error.SkipZigTest;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try makeDeepTmpTree(tmp.dir, state.io);
    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const md5_q = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree() orderby f.name select f.md5;",
        .{dir_path},
    );
    defer std.testing.allocator.free(md5_q);
    const size_q = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree() orderby f.name select f.size;",
        .{dir_path},
    );
    defer std.testing.allocator.free(size_q);

    // Act
    const md5 = try runQuery(md5_q);
    const size = try runQuery(size_q);

    // Assert
    try std.testing.expectEqualStrings("5d41402abc4b2a76b9719d911017c592\n7d793037a0760186574b0282f2f435e7\n", md5.out);
    try std.testing.expectEqualStrings("", md5.err);
    try std.testing.expectEqualStrings("5\n5\n", size.out);
    try std.testing.expectEqualStrings("", size.err);
}

test "compile+run walk roots follow the saved file, not the query" {
    if (comptime builtin.target.os.tag == .windows) return error.SkipZigTest;

    // Arrange: one saved file, then two directories that only print size.
    setup();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(state.io, "keep", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "keep/a.txt", .data = "hello" });
    try tmp.dir.createDir(state.io, "drop1", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "drop1/a.txt", .data = "x" });
    try tmp.dir.createDir(state.io, "drop2", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "drop2/a.txt", .data = "y" });
    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const query = try std.testing.allocator.print(
        \\from dir d in '{s}/keep' from file f in d select f into saved;
        \\from dir d in '{s}/drop1' from file f in d select f.size;
        \\from dir d in '{s}/drop2' from file f in d select f.size;
        \\from string s in 'x' select saved.md5;
    ,
        .{ dir_path, dir_path, dir_path },
    );
    defer std.testing.allocator.free(query);

    const Callback = struct {
        fn cb(ast: ?*c.fend_node_t) callconv(.c) void {
            if (front.handleQueryAst(ast)) |r| noteReported(r);
        }
    };
    state.source_name = "<query>";
    state.source_text = query;
    state.had_error = false;
    state.syntax_check = false;
    diag.clearLast();
    diag.setOnReported(noteReported);
    defer diag.setOnReported(null);
    run_err_len = 0;
    const saved_stderr = test_stderr.mute();
    defer if (saved_stderr >= 0) test_stderr.restore(saved_stderr);
    front.fend_translation_unit_init(Callback.cb);
    defer front.fend_translation_unit_cleanup();
    out_writer = .fixed(&out_buf);

    // Act
    _ = try front.parseQuery(query);

    // Assert: md5("hello"), and only the saved directory's descriptor remains.
    try std.testing.expect(!state.had_error);
    try std.testing.expectEqualStrings("", run_err_buf[0..run_err_len]);
    try std.testing.expectEqualStrings(
        "1\n1\n5d41402abc4b2a76b9719d911017c592\n",
        std.Io.Writer.buffered(&out_writer),
    );
    try std.testing.expectEqual(@as(usize, 1), state.walk_roots.map.count() + state.walk_roots.unshared.items.len);
}

test "compile+run walk files stay hashable after script into binding" {
    if (comptime builtin.target.os.tag == .windows) return error.SkipZigTest;

    // Arrange: the first query's walk and arena are gone before the second
    // query hashes the saved files; the walk-root handle must outlive them.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try makeDeepTmpTree(tmp.dir, state.io);
    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const q = try std.testing.allocator.print(
        \\from dir d in '{s}' from file f in d.tree() select f into saved;
        \\from file g in saved orderby g.name select g.md5;
    ,
        .{dir_path},
    );
    defer std.testing.allocator.free(q);

    // Act
    const got = try runQuery(q);

    // Assert
    try std.testing.expectEqualStrings("5d41402abc4b2a76b9719d911017c592\n7d793037a0760186574b0282f2f435e7\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run replaced walk directory is read from the new directory" {
    // Arrange: one translation unit, two queries. Between them the walked
    // directory is renamed away and a new directory is created at the same path.
    setup();
    state.syntax_check = false;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const perms = std.Io.Dir.Permissions.default_dir;
    try tmp.dir.createDir(state.io, "sample", perms);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "sample/a.txt", .data = "hello" });
    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const sample = try tmpFileQueryPath(std.testing.allocator, dir_path, "sample");
    defer std.testing.allocator.free(sample);
    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d select f.md5;",
        .{sample},
    );
    defer std.testing.allocator.free(query);

    const Callback = struct {
        fn cb(ast: ?*c.fend_node_t) callconv(.c) void {
            if (front.handleQueryAst(ast)) |r| noteReported(r);
        }
    };
    state.source_name = "<query>";
    state.source_text = query;
    state.had_error = false;
    diag.clearLast();
    diag.setOnReported(noteReported);
    defer diag.setOnReported(null);
    run_err_len = 0;
    const saved_stderr = test_stderr.mute();
    defer if (saved_stderr >= 0) test_stderr.restore(saved_stderr);
    front.fend_translation_unit_init(Callback.cb);
    defer front.fend_translation_unit_cleanup();

    out_writer = .fixed(&out_buf);
    _ = try front.parseQuery(query);
    try std.testing.expect(!state.had_error);
    try std.testing.expectEqualStrings(
        "5d41402abc4b2a76b9719d911017c592\n",
        std.Io.Writer.buffered(&out_writer),
    );

    // Act
    try tmp.dir.rename("sample", tmp.dir, "sample_old", state.io);
    try tmp.dir.createDir(state.io, "sample", perms);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "sample/a.txt", .data = "world" });
    state.had_error = false;
    run_err_len = 0;
    out_writer = .fixed(&out_buf);
    _ = try front.parseQuery(query);

    // Assert: md5("world"), and the query still succeeds.
    try std.testing.expect(!state.had_error);
    try std.testing.expectEqualStrings("", run_err_buf[0..run_err_len]);
    try std.testing.expectEqualStrings(
        "7d793037a0760186574b0282f2f435e7\n",
        std.Io.Writer.buffered(&out_writer),
    );
}

test "compile+run dir.tree() does not mutate original dir" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "top.txt", .data = "t" });
    try tmp.dir.createDir(state.io, "sub", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "sub/nested.txt", .data = "nn" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        \\from dir d in '{s}'
        \\from file f in d.tree()
        \\from file g in d
        \\select g.size;
    ,
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("1\n1\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run dir.tree property access is invalid" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' where d.tree == true select d.path;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run dir.tree(true) is type mismatch" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree(true) select f.path;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run dir.tree(0) matches flat listing" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "top.txt", .data = "t" });
    try tmp.dir.createDir(state.io, "sub", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "sub/nested.txt", .data = "nn" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree(0) orderby f.size select f.size;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("1\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run multi-key orderby sorts by the secondary key on ties" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b.txt", .data = "x" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "x" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const asc_q = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d orderby f.size, f.name select f.name;",
        .{dir_path},
    );
    defer std.testing.allocator.free(asc_q);
    const desc_q = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d orderby f.size, f.name descending select f.name;",
        .{dir_path},
    );
    defer std.testing.allocator.free(desc_q);

    // Act
    const got_asc = try runQuery(asc_q);
    const got_desc = try runQuery(desc_q);

    // Assert
    try std.testing.expectEqualStrings("", got_asc.err);
    try std.testing.expectEqualStrings("a.txt\nb.txt\n", got_asc.out);
    try std.testing.expectEqualStrings("", got_desc.err);
    try std.testing.expectEqualStrings("b.txt\na.txt\n", got_desc.out);
}

test "compile+run dir.tree(1) stops after one subdirectory level" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "top.txt", .data = "t" });
    try tmp.dir.createDir(state.io, "sub", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "sub/mid.txt", .data = "mm" });
    try tmp.dir.createDir(state.io, "sub/deep", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "sub/deep/bot.txt", .data = "bbb" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const q1 = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree(1) orderby f.size select f.size;",
        .{dir_path},
    );
    defer std.testing.allocator.free(q1);

    const q2 = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree(2) orderby f.size select f.size;",
        .{dir_path},
    );
    defer std.testing.allocator.free(q2);

    // Act
    const got1 = try runQuery(q1);
    const got2 = try runQuery(q2);

    // Assert
    try std.testing.expectEqualStrings("1\n2\n", got1.out);
    try std.testing.expectEqualStrings("", got1.err);
    try std.testing.expectEqualStrings("1\n2\n3\n", got2.out);
    try std.testing.expectEqualStrings("", got2.err);
}

test "compile+run dir.tree(-1) is invalid tree depth" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree(-1) select f.path;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("tree depth must be non-negative", got.err);
}

test "compile+run dir.tree two args is arity error" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree(1, 2) select f.path;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("wrong number of method arguments", got.err);
}

test "compile+run dir.tree() without skipErrors fails on unreadable subdir" {
    if (comptime @import("builtin").os.tag == .windows) return;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer {
        tmp.dir.setFilePermissions(state.io, "denied", .fromMode(0o700), .{}) catch {};
        tmp.cleanup();
    }

    try tmp.dir.writeFile(state.io, .{ .sub_path = "ok.txt", .data = "ok" });
    try tmp.dir.createDir(state.io, "denied", .fromMode(0));

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree() select f.path;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expect(std.mem.startsWith(u8, got.err, "I/O failure (missing path or unreadable file/directory):"));
    try std.testing.expect(std.mem.find(u8, got.err, "denied") != null);
}

test "compile+run dir.tree().skipErrors() skips unreadable subdir" {
    if (comptime @import("builtin").os.tag == .windows) return;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer {
        tmp.dir.setFilePermissions(state.io, "denied", .fromMode(0o700), .{}) catch {};
        tmp.cleanup();
    }

    try tmp.dir.writeFile(state.io, .{ .sub_path = "ok.txt", .data = "ok" });
    try tmp.dir.createDir(state.io, "denied", .fromMode(0));

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree().skipErrors() select f.name;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("ok.txt\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

/// Joins `<tmp>/denied` (mode 0, holds one file) into an l2h `from dir`
/// query. Returns null when the directory still opens for listing (root).
fn unreadableRootQuery(tmp: anytype, comptime fmt: []const u8) !?[]u8 {
    try tmp.dir.createDir(state.io, "denied", .fromMode(0o700));
    try tmp.dir.writeFile(state.io, .{ .sub_path = "denied/hidden.txt", .data = "x" });
    try tmp.dir.setFilePermissions(state.io, "denied", .fromMode(0), .{});
    if (tmp.dir.openDir(state.io, "denied", .{ .iterate = true })) |opened| {
        var d = opened;
        d.close(state.io);
        return null;
    } else |_| {}

    const tmp_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(tmp_path);
    return try std.testing.allocator.print(fmt, .{tmp_path});
}

test "compile+run skipErrors() skips an unreadable root directory" {
    if (comptime @import("builtin").os.tag == .windows) return;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer {
        tmp.dir.setFilePermissions(state.io, "denied", .fromMode(0o700), .{}) catch {};
        tmp.cleanup();
    }
    const query = (try unreadableRootQuery(
        tmp,
        "from dir d in '{s}/denied' from file f in d.skipErrors() select f.name;",
    )) orelse return error.SkipZigTest;
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("", got.out);
}

test "compile+run join over skipErrors() skips an unreadable root directory" {
    if (comptime @import("builtin").os.tag == .windows) return;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer {
        tmp.dir.setFilePermissions(state.io, "denied", .fromMode(0o700), .{}) catch {};
        tmp.cleanup();
    }
    const query = (try unreadableRootQuery(
        tmp,
        "from dir d in '{s}/denied' join file f in d.skipErrors() on d.path equals f.path select f.name;",
    )) orelse return error.SkipZigTest;
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("", got.out);
}

test "compile+run unreadable root directory without skipErrors is an I/O error" {
    if (comptime @import("builtin").os.tag == .windows) return;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer {
        tmp.dir.setFilePermissions(state.io, "denied", .fromMode(0o700), .{}) catch {};
        tmp.cleanup();
    }
    const query = (try unreadableRootQuery(
        tmp,
        "from dir d in '{s}/denied' from file f in d select f.name;",
    )) orelse return error.SkipZigTest;
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expect(std.mem.startsWith(u8, got.err, "I/O failure (missing path or unreadable file/directory):"));
    try std.testing.expect(std.mem.find(u8, got.err, "denied") != null);
}

test "compile+run skipErrors().tree() composes flags" {
    if (comptime @import("builtin").os.tag == .windows) return;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer {
        tmp.dir.setFilePermissions(state.io, "denied", .fromMode(0o700), .{}) catch {};
        tmp.cleanup();
    }

    try tmp.dir.writeFile(state.io, .{ .sub_path = "ok.txt", .data = "ok" });
    try tmp.dir.createDir(state.io, "denied", .fromMode(0));

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.skipErrors().tree() select f.name;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("ok.txt\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run tree stream filters many files without orderby" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var i: usize = 0;
    while (i < 64) : (i += 1) {
        var name_buf: [32]u8 = undefined;
        const name = try std.mem.print(&name_buf, "f{d:0>3}.txt", .{i});
        try tmp.dir.writeFile(state.io, .{ .sub_path = name, .data = "x" });
    }
    try tmp.dir.writeFile(state.io, .{ .sub_path = "keep.txt", .data = "keep" });
    try tmp.dir.createDir(state.io, "sub", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "sub/nested.txt", .data = "n" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree() where f.name == 'keep.txt' select f.name;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("keep.txt\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run from file in Dir via Seq survives row arena reset" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b.txt", .data = "bb" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "c.txt", .data = "ccc" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    // Native separators: runtime path.join on Windows emits `\`.
    const a_txt = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "a.txt" });
    defer std.testing.allocator.free(a_txt);
    const b_txt = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "b.txt" });
    defer std.testing.allocator.free(b_txt);
    const c_txt = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "c.txt" });
    defer std.testing.allocator.free(c_txt);

    const query = try std.testing.allocator.print(
        \\from string s in 'x'
        \\from dir dd in from dir t in '{s}' select t
        \\from file f in dd
        \\orderby f.path
        \\select f.path;
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    const expect = try std.testing.allocator.print(
        "{s}\n{s}\n{s}\n",
        .{ a_txt, b_txt, c_txt },
    );
    defer std.testing.allocator.free(expect);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(expect, got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run orderby f.path restores lex order over tree" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(state.io, .{ .sub_path = "b.txt", .data = "b" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });
    try tmp.dir.createDir(state.io, "m", std.Io.Dir.Permissions.default_dir);
    try tmp.dir.writeFile(state.io, .{ .sub_path = "m/c.txt", .data = "c" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d.tree() orderby f.path select f.name;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("a.txt\nb.txt\nc.txt\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run where f.readable filters unreadable files" {
    if (comptime @import("builtin").os.tag == .windows) return;

    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer {
        tmp.dir.setFilePermissions(state.io, "locked.txt", .fromMode(0o644), .{}) catch {};
        tmp.cleanup();
    }

    try tmp.dir.writeFile(state.io, .{ .sub_path = "ok.txt", .data = "ok" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "locked.txt", .data = "secret" });
    try tmp.dir.setFilePermissions(state.io, "locked.txt", .fromMode(0), .{});

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d where f.readable select f.name;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("ok.txt\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run file.readable is a valid bare where predicate" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' from file f in d where f.readable select f.size;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("1\n", got.out);
    try std.testing.expectEqualStrings("", got.err);
}

test "compile+run file.tree() is invalid method receiver" {
    // Arrange
    const query = "from file f in 'x' select f.tree();";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid method receiver", got.err);
}

test "compile+run boolean literals as values and predicates" {
    // Arrange

    // Act
    const select_true = try runQuery("from string s in 'a' select true;");
    const select_false = try runQuery("from string s in 'a' select false;");
    const where_true = try runQuery("from string s in 'a' where true select s.size;");
    const where_false = try runQuery("from string s in 'a' where false select s.size;");

    // Assert
    try std.testing.expectEqualStrings("true\n", select_true.out);
    try std.testing.expectEqualStrings("", select_true.err);
    try std.testing.expectEqualStrings("false\n", select_false.out);
    try std.testing.expectEqualStrings("", select_false.err);
    try std.testing.expectEqualStrings("1\n", where_true.out);
    try std.testing.expectEqualStrings("", where_true.err);
    try std.testing.expectEqualStrings("", where_false.out);
    try std.testing.expectEqualStrings("", where_false.err);
}

test "compile+run file.tree is invalid property" {
    // Arrange
    const query = "from file f in 'x' where f.tree == 1 select f.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run dir.size is invalid property" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' select d.size;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run hash digest wrong length for algorithm" {
    // Arrange
    const query = "from hash h in '202CB962AC59075B964B07152D234B70' select h.sha1;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid hash digest for the selected algorithm", got.err);
    try std.testing.expectEqual(@as(c_int, 1), run_span.first_line);
    try std.testing.expectEqual(@as(c_int, 58), run_span.first_column);
}

test "compile+run into md5 then restore as sha1 reports invalid digest" {
    // Arrange
    const query =
        "from string s in '123' select s.md5 into h123 from hash h in h123 select h.sha1;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid hash digest for the selected algorithm", got.err);
}

test "compile+run hash restore success prints runner output without duplicate digest" {
    // Arrange
    const query = "from hash x in 'D41D8CD98F00B204E9800998ECF8427E' select x.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(std.mem.find(u8, got.out, "Initial string is: Empty string") != null);
    try std.testing.expect(std.mem.find(u8, got.out, "D41D8CD98F00B204E9800998ECF8427E") == null);
    try std.testing.expect(std.mem.find(u8, got.out, "d41d8cd98f00b204e9800998ecf8427e") == null);
}

test "compile+run hash restore value preserves input casing off the bare select" {
    // Arrange
    const query = "from hash x in 'D41d8cd98F00B204E9800998ECF8427E' select { x.md5 };";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(std.mem.find(u8, got.out, "Initial string is: Empty string") != null);
    try std.testing.expect(std.mem.find(u8, got.out, "D41d8cd98F00B204E9800998ECF8427E\n") != null);
}

test "compile+run hash restore knobs via let does not mutate original" {
    // Arrange
    const query =
        \\from hash x in '202CB962AC59075B964B07152D234B70'
        \\let h = x.min(3).max(7).noProbe()
        \\select { xn = x.min, xm = x.max, xnp = x.noProbe, hn = h.min, hm = h.max, hnp = h.noProbe }.json();
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(
        "{\"xn\":1,\"xm\":10,\"xnp\":false,\"hn\":3,\"hm\":7,\"hnp\":true}\n",
        got.out,
    );
}

test "compile+run hash restore noProbe skips timing probe line" {
    // Arrange
    const with_probe =
        "from hash x in '202CB962AC59075B964B07152D234B70' select x.md5;";
    const without_probe =
        "from hash x in '202CB962AC59075B964B07152D234B70' select x.noProbe().md5;";

    // Act
    const probed = try runQuery(with_probe);
    const quiet = try runQuery(without_probe);

    // Assert
    try std.testing.expectEqualStrings("", probed.err);
    try std.testing.expectEqualStrings("", quiet.err);
    try std.testing.expect(std.mem.find(u8, probed.out, "May take approximately") != null);
    try std.testing.expect(std.mem.find(u8, quiet.out, "May take approximately") == null);
    try std.testing.expect(std.mem.find(u8, quiet.out, "Initial string is: 123") != null);
    // Method-chained restore must not reprint the bound digest (#335).
    try std.testing.expect(std.mem.find(u8, quiet.out, "202CB962AC59075B964B07152D234B70") == null);
}

test "compile+run hash restore via method chain does not duplicate digest" {
    // Arrange
    const query =
        "from hash x in '202CB962AC59075B964B07152D234B70' select x.dict('0123456789').min(1).max(3).noProbe().md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(std.mem.find(u8, got.out, "Initial string is: 123") != null);
    try std.testing.expect(std.mem.find(u8, got.out, "202CB962AC59075B964B07152D234B70") == null);
}

test "compile+run hash restore via record field does not duplicate digest" {
    // Arrange
    const via_field =
        "from hash x in '202CB962AC59075B964B07152D234B70' let r = { h = x } select r.h.noProbe().md5;";
    const via_nested =
        "from hash x in '202CB962AC59075B964B07152D234B70' let r = { inner = { h = x } } select r.inner.h.noProbe().md5;";

    // Act
    const field = try runQuery(via_field);
    const nested = try runQuery(via_nested);

    // Assert
    try std.testing.expectEqualStrings("", field.err);
    try std.testing.expectEqualStrings("", nested.err);
    try std.testing.expect(std.mem.find(u8, field.out, "Initial string is: 123") != null);
    try std.testing.expect(std.mem.find(u8, nested.out, "Initial string is: 123") != null);
    try std.testing.expect(std.mem.find(u8, field.out, "202CB962AC59075B964B07152D234B70") == null);
    try std.testing.expect(std.mem.find(u8, nested.out, "202CB962AC59075B964B07152D234B70") == null);
}

test "compile+run hash non-algo props print on bare select" {
    // Arrange
    const query =
        \\from hash x in 'D41D8CD98F00B204E9800998ECF8427E'
        \\select { x.min, x.max, x.noProbe };
    ;
    const bare_min = "from hash x in 'D41D8CD98F00B204E9800998ECF8427E' select x.min;";
    const bare_max = "from hash x in 'D41D8CD98F00B204E9800998ECF8427E' select x.max;";
    const bare_noprobe = "from hash x in 'D41D8CD98F00B204E9800998ECF8427E' select x.noProbe;";
    const bare_dict = "from hash x in 'D41D8CD98F00B204E9800998ECF8427E' select x.dict;";

    // Act
    const rec = try runQuery(query);
    const min_got = try runQuery(bare_min);
    const max_got = try runQuery(bare_max);
    const noprobe_got = try runQuery(bare_noprobe);
    const dict_got = try runQuery(bare_dict);

    // Assert
    try std.testing.expectEqualStrings("", rec.err);
    try std.testing.expectEqualStrings("1\n10\nfalse\n", rec.out);
    try std.testing.expectEqualStrings("", min_got.err);
    try std.testing.expectEqualStrings("1\n", min_got.out);
    try std.testing.expectEqualStrings("", max_got.err);
    try std.testing.expectEqualStrings("10\n", max_got.out);
    try std.testing.expectEqualStrings("", noprobe_got.err);
    try std.testing.expectEqualStrings("false\n", noprobe_got.out);
    try std.testing.expectEqualStrings("", dict_got.err);
    try std.testing.expectEqualStrings("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ\n", dict_got.out);
}

test "compile+run hash.dict is invalid on string" {
    // Arrange
    const query = "from string s in 'abc' select s.dict('x').md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid method receiver", got.err);
}

test "compile+run hash.min is invalid property on string" {
    // Arrange
    const query = "from string s in 'abc' where s.min == 1 select s.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run hash restore honors custom dict and bounds" {
    // Arrange
    const query =
        "from hash x in '202CB962AC59075B964B07152D234B70' select x.dict('0123456789').max(3).noProbe().md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(std.mem.find(u8, got.out, "Initial string is: 123") != null);
    try std.testing.expect(std.mem.find(u8, got.out, "202CB962AC59075B964B07152D234B70") == null);
}

test "compile+run hash.min(0) is InvalidRestoreBound" {
    // Arrange
    const query = "from hash x in '202CB962AC59075B964B07152D234B70' select x.min(0);";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("restore min/max must be at least 1", got.err);
}

test "compile+run hash.min(-1) is not file-window InvalidWindow" {
    // Arrange
    const query = "from hash x in '202CB962AC59075B964B07152D234B70' select x.min(-1);";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("restore min/max must be at least 1", got.err);
}

test "compile+run hash.min overflow is value out of integer range" {
    // Arrange
    const query = "from hash x in '202CB962AC59075B964B07152D234B70' select x.min(2147483648);";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("value out of integer range", got.err);
}

test "compile+run hash min greater than max is InvalidRestoreRange at restore" {
    // Arrange
    const query = "from hash x in '202CB962AC59075B964B07152D234B70' select x.min(5).max(2).md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("restore min length is greater than max", got.err);
    try std.testing.expect(std.mem.find(u8, got.out, "Minimum password length") == null);
}

test "compile+run hash min/max order does not matter" {
    // Arrange
    // md5('aaaaaaaaaaa'): length 11 is above the default max of 10, so
    // min(11) comes first while max is still 10.
    const min_first = "from hash x in 'd57f21e6a273781dbf8b7657940f3b03' select x.dict('a').min(11).max(12).noProbe().md5;";
    const max_first = "from hash x in 'd57f21e6a273781dbf8b7657940f3b03' select x.dict('a').max(12).min(11).noProbe().md5;";

    // Act
    const got_min_first = try runQuery(min_first);
    const got_max_first = try runQuery(max_first);

    // Assert
    try std.testing.expectEqualStrings("", got_min_first.err);
    try std.testing.expect(std.mem.find(u8, got_min_first.out, "Initial string is: aaaaaaaaaaa\n") != null);
    try std.testing.expectEqualStrings("", got_max_first.err);
    try std.testing.expect(std.mem.find(u8, got_max_first.out, "Initial string is: aaaaaaaaaaa\n") != null);
}

test "compile+run reading inverted hash bounds does not restore or fail" {
    // Arrange
    const query = "from hash x in '202CB962AC59075B964B07152D234B70' let y = x.min(5).max(2) select { y.min, y.max }.csv();";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("5,2\n", got.out);
}

test "compile+run oversized hash.max is restore length not invalid digest" {
    // Arrange
    const query =
        "from hash x in '202CB962AC59075B964B07152D234B70' select x.max(999999999).noProbe().md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("restore max length is too big", got.err);
    try std.testing.expect(std.mem.find(u8, got.out, "Max string length is too big: 999999999") != null);
}

test "compile+run invalid group property fails during compilation" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\group s by s.size into g
        \\select g.nope;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run typed record field access works" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let r = { s, s.size }
        \\orderby r.size descending
        \\select r.s;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run explicit record alias and auto-name mix works" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let r = { digest = s.md5, s.size }
        \\select r.digest;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("900150983cd24fb0d6963f7d28e17f72\n", got.out);
}

test "compile+run missing typed record field fails during compilation" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let r = { s }
        \\select r.nope;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run duplicate record field fails during compilation" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let r = { digest = s.md5, digest = s.sha1 }
        \\select r.digest;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("duplicate record field name", got.err);
}

test "compile+run chained prop in record needs explicit field name" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let r = { s.md5.md5 }
        \\select r;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(
        "cannot infer a record field name for this expression; use `name = expr`",
        got.err,
    );
}

test "compile+run method chain prop in record needs explicit field name" {
    // Arrange
    const query =
        \\from hash x in 'D41D8CD98F00B204E9800998ECF8427E'
        \\let r = { x.noProbe().md5 }
        \\select r;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings(
        "cannot infer a record field name for this expression; use `name = expr`",
        got.err,
    );
}

test "compile+run nested query in let produces sequence value" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let items = from string t in s select t.md5
        \\select items;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("900150983cd24fb0d6963f7d28e17f72\n", got.out);
}

test "compile+run nested query in select produces sequence value" {
    // Arrange
    const query =
        "from string s in 'abc' select from string t in s select t;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run nested query in record field works" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let r = { items = from string t in s select t.md5 }
        \\select r.items;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("900150983cd24fb0d6963f7d28e17f72\n", got.out);
}

test "compile+run match operand mismatch fails during compilation" {
    // Arrange
    const query = "from string s in 'abc' where s.size ~ 'x' select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run match pattern must be string" {
    // Arrange
    const query = "from string s in 'abc' where s ~ 3 select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run from file rejects directory path" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const query = try std.testing.allocator.print(
        "from file f in '{s}' select f.path;",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    const expect_err = try std.testing.allocator.print(
        "I/O failure (missing path or unreadable file/directory): {s}",
        .{dir_path},
    );
    defer std.testing.allocator.free(expect_err);
    try std.testing.expectEqualStrings(expect_err, got.err);
}

test "compile+run from file over int source fails during compilation" {
    // Arrange
    const query = "from file f in 1 select f.size;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("source expression type does not match the declared range kind", got.err);
}

test "compile+run equality operand mismatch fails during compilation" {
    // Arrange
    const query = "from string s in 'abc' where s == 1 select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run join key mismatch fails during compilation" {
    // Arrange
    const query =
        \\from string a in 'abc'
        \\join string b in 'x' on a equals b.size
        \\select a;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run singleton orderby rejects incomparable script key" {
    // Arrange
    const query =
        \\from string s in 'abc' select { s } into r;
        \\from string t in 'x' orderby r select t;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch", got.err);
}

test "compile+run singleton group by rejects incomparable script key" {
    // Arrange
    const query =
        \\from string s in 'abc' select { s } into r;
        \\from string t in 'x' group t by r into g select g.key;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch", got.err);
}

test "compile+run orderby key must be comparable" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\group s by s.size into g
        \\orderby g.items
        \\select g.key;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run group items property access stays typed" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\group s by s.size into g
        \\from string item in g.items
        \\select item;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run group by record key fails during compilation" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\group s by { s } into g
        \\select g.key;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run from file in string sequence fails during compilation" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let xs = from string t in s select t
        \\from file f in xs
        \\select f.size;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("source expression type does not match the declared range kind", got.err);
}

test "compile+run nested query as where exists predicate" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\where from string t in 'ab' where t.size == s.size select t
        \\select s;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.out);
}

test "compile+run nested query where exists keeps matching row" {
    // Arrange
    const query =
        \\from string s in 'ab'
        \\where from string t in 'xy' where t.size == s.size select t
        \\select s;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("ab\n", got.out);
}

test "compile+run nested query in orderby singleton unwrap" {
    // Arrange
    const query =
        \\from string s in 'bb'
        \\from string t in 'a'
        \\orderby from string x in t select x.size
        \\select t;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("a\n", got.out);
}

test "compile+run from in nested query sequence" {
    // Arrange
    const query =
        "from string x in from string t in 'abc' select t select x;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run join in nested query sequence" {
    // Arrange
    const query =
        \\from string a in 'ab'
        \\join string b in from string t in 'xy' select t
        \\on a.size equals b.size
        \\select a;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("ab\n", got.out);
}

test "compile+run join key nested query singleton unwrap" {
    // Arrange
    const query =
        \\from string a in 'abc'
        \\join string b in 'xyz'
        \\on a.size equals from string t in b select t.size
        \\select a;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run group by nested query key" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\group s by from string t in s select t.size into g
        \\select g.key;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("3\n", got.out);
}

test "compile+run from in nested query wrong item kind fails during compilation" {
    // Arrange
    const query =
        "from file f in from string t in 'abc' select t select f.size;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("source expression type does not match the declared range kind", got.err);
}

test "compile+run nested query uses outer binding in inner source" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let xs = from string t in s select t
        \\from string x in xs
        \\select x;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run invalid property on nested sequence fails during compilation" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let items = from string t in s select t
        \\select items.size;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run Seq.count() returns cardinality" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b", .data = "b" });
    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);
    const many_q = try std.testing.allocator.print(
        \\from string s in 'x'
        \\let items = from dir d in '{s}' from file f in d select f.path
        \\select items.count();
    ,
        .{path},
    );
    defer std.testing.allocator.free(many_q);

    // Act
    const one = try runQuery(
        \\from string s in 'abc'
        \\let items = from string t in s select t
        \\select items.count();
    );

    const empty = try runQuery(
        \\from string s in 'abc'
        \\let items = from string t in s where false select t
        \\select items.count();
    );

    const many = try runQuery(many_q);

    // Assert
    try std.testing.expectEqualStrings("1\n", one.out);
    try std.testing.expectEqualStrings("", one.err);
    try std.testing.expectEqualStrings("0\n", empty.out);
    try std.testing.expectEqualStrings("", empty.err);
    try std.testing.expectEqualStrings("", many.err);
    try std.testing.expectEqualStrings("2\n", many.out);
}

test "compile+run group items.count() returns group size" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\group s by s.size into g
        \\select g.items.count();
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("1\n", got.out);
}

test "compile+run count() on non-Seq is invalid method receiver" {
    // Arrange
    const query = "from string s in 'abc' select s.count();";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid method receiver", got.err);
}

test "compile+run count() with args is InvalidMethodArity" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let items = from string t in s select t
        \\select items.count(1);
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("wrong number of method arguments", got.err);
}

test "compile+run bare Seq.count is invalid property" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let items = from string t in s select t
        \\select items.count;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid property for this value type", got.err);
}

test "compile+run Seq.count() after script into across statements" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b", .data = "b" });
    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);
    const query = try std.testing.allocator.print(
        \\from dir d in '{s}' from file f in d select f into files;
        \\from string _ in 'x' select files.count();
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("2\n", got.out);
}

test "compile+run shallow nested query succeeds within depth limit" {
    // Arrange
    var buf: [4096]u8 = undefined;
    var fbs = std.Io.Writer.fixed(&buf);
    try fbs.writeAll("from string s in 'abc' ");
    // 5 levels of `let xsN = from string t in xsN-1 select t`
    try fbs.writeAll("let x0 = from string t in s select t ");
    var i: u32 = 1;
    while (i <= 5) : (i += 1) {
        try fbs.print("let x{d} = from string t in x{d} select t ", .{ i, i - 1 });
    }
    try fbs.writeAll("select x5;");

    // Act
    const got = try runQuery(std.Io.Writer.buffered(&fbs));

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("abc\n", got.out);
}

test "compile+run deeply nested query reports QueryTooDeep" {
    // Arrange
    var buf: [128 * 1024]u8 = undefined;
    var fbs = std.Io.Writer.fixed(&buf);
    try fbs.writeAll("from string s in 'abc' select ");
    const depth = compile.MAX_QUERY_DEPTH + 4;
    var i: u32 = 0;
    while (i < depth) : (i += 1) {
        try fbs.writeAll("from string t in s select ");
    }
    try fbs.writeAll("t;");

    // Act
    const got = try runQuery(std.Io.Writer.buffered(&fbs));

    // Assert
    try std.testing.expectEqualStrings("query nesting too deep", got.err);
}

test "compile+run record sfv via let" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let o = { name = 'x', digest = s.md5 }
        \\select o.sfv();
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("x    900150983cd24fb0d6963f7d28e17f72\n", got.out);
}

test "compile+run record checksum via into" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\select { path = '/tmp/x', digest = s.md5 } into o
        \\select o.checksum();
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("900150983cd24fb0d6963f7d28e17f72  /tmp/x\n", got.out);
}

test "compile+run script record field names survive later statements" {
    // Arrange
    const query =
        \\from string s in 'abc' select { path = '/tmp/x', digest = s.md5 } into o;
        \\from string t in 'churn-allocator-padding-xxxxxxxx' select t;
        \\from string u in 'q' select o.path;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("churn-allocator-padding-xxxxxxxx\n/tmp/x\n", got.out);
}

test "compile+run json nesting past the stringify limit is an error" {
    // Arrange: one seed record, 256 rewraps, and the outer `{ a }` is 258 objects.
    const gpa = std.testing.allocator;
    var q: std.ArrayList(u8) = .empty;
    defer q.deinit(gpa);
    try q.appendSlice(gpa, "from string s in 'x'\nlet a = { t = s }\n");
    for (0..256) |_| try q.appendSlice(gpa, "let a = { t = a }\n");
    try q.appendSlice(gpa, "select { a }.json();\n");

    // Act
    const got = try runQuery(q.items);

    // Assert
    try std.testing.expectEqualStrings("", got.out);
    try std.testing.expectEqualStrings("json nesting too deep", got.err);
}

test "compile+run record json and jsonPretty" {
    // Arrange
    const compact_q =
        \\from string s in 'abc'
        \\let o = { a = 'x', n = s.size }
        \\select o.json();
    ;

    // Act
    const compact = try runQuery(compact_q);

    // Assert
    try std.testing.expectEqualStrings("", compact.err);
    try std.testing.expectEqualStrings("{\"a\":\"x\",\"n\":3}\n", compact.out);

    const pretty_q =
        \\from string s in 'abc'
        \\let o = { a = 'x', n = s.size }
        \\select o.jsonPretty();
    ;
    const pretty = try runQuery(pretty_q);
    try std.testing.expectEqualStrings("", pretty.err);
    try std.testing.expectEqualStrings("{\n  \"a\": \"x\",\n  \"n\": 3\n}\n", pretty.out);
}

test "compile+run jsonPretty allows nested record fields" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let hashes = { digest = s.md5, n = s.size }
        \\select { path = 'x', hashes } into o
        \\select o.json();
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(
        "{\"path\":\"x\",\"hashes\":{\"digest\":\"900150983cd24fb0d6963f7d28e17f72\",\"n\":3}}\n",
        got.out,
    );
}

test "compile+run record csv spaced tabbed" {
    // Arrange
    const csv_q =
        \\from string s in 'abc'
        \\let o = { a = 'one', b = 'two' }
        \\select o.csv();
    ;

    // Act
    const csv = try runQuery(csv_q);

    // Assert
    try std.testing.expectEqualStrings("", csv.err);
    try std.testing.expectEqualStrings("one,two\n", csv.out);

    const spaced_q =
        \\from string s in 'abc'
        \\let o = { a = 'one', b = 'two' }
        \\select o.spaced();
    ;
    const spaced = try runQuery(spaced_q);
    try std.testing.expectEqualStrings("", spaced.err);
    try std.testing.expectEqualStrings("one two\n", spaced.out);

    const tabbed_q =
        \\from string s in 'abc'
        \\let o = { a = 'one', b = 'two' }
        \\select o.tabbed();
    ;
    const tabbed = try runQuery(tabbed_q);
    try std.testing.expectEqualStrings("", tabbed.err);
    try std.testing.expectEqualStrings("one\ttwo\n", tabbed.out);
}

test "compile+run bare record still prints one line per field" {
    // Arrange
    const query =
        "from string s in 'abc' select { a = '1', b = '2' };";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("1\n2\n", got.out);
}

test "compile+run method on non-record reports InvalidMethodReceiver" {
    // Arrange

    // Act
    const got = try runQuery("from string s in 'abc' select s.sfv();");

    // Assert
    try std.testing.expectEqualStrings("invalid method receiver", got.err);
}

test "compile+run hash-check method on string match and mismatch" {
    // Arrange
    const match_q = "from string s in 'abc' select s.md5('900150983cd24fb0d6963f7d28e17f72');";

    // Act
    const match_got = try runQuery(match_q);

    // Assert
    try std.testing.expectEqualStrings("", match_got.err);
    try std.testing.expectEqualStrings("true\n", match_got.out);

    const mismatch_q = "from string s in 'abc' select s.md5('deadbeef');";
    const mismatch_got = try runQuery(mismatch_q);
    try std.testing.expectEqualStrings("", mismatch_got.err);
    try std.testing.expectEqualStrings("false\n", mismatch_got.out);
}

test "compile+run hash-check unwraps nested query arg" {
    // Arrange
    const query =
        "from string s in 'abc' select s.md5(from string t in 'abc' select t.md5);";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("true\n", got.out);
}

test "compile+run hash-check unwraps let-bound singleton seq arg" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let expected = from string t in 'abc' select t.md5
        \\select s.md5(expected);
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("true\n", got.out);
}

test "compile+run hash-check empty seq arg reports TypeMismatch" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let expected = from string t in 'abc' where false select t.md5
        \\select s.md5(expected);
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch", got.err);
}

test "compile+run hash-check method is case-insensitive" {
    // Arrange
    const query = "from string s in 'abc' select s.md5('900150983CD24FB0D6963F7D28E17F72');";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("true\n", got.out);
}

test "compile+run hash-check method in where filters" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\where s.md5('900150983cd24fb0d6963f7d28e17f72')
        \\select s;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("abc\n", got.out);

    const miss =
        \\from string s in 'abc'
        \\where s.md5('nope')
        \\select s;
    ;
    const miss_got = try runQuery(miss);
    try std.testing.expectEqualStrings("", miss_got.err);
    try std.testing.expectEqualStrings("", miss_got.out);
}

test "compile+run hash-check method with json record" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let valid = s.md5('900150983CD24FB0D6963F7D28E17F72')
        \\let result = { path = 'x', valid }
        \\select result.json();
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("{\"path\":\"x\",\"valid\":true}\n", got.out);
}

test "compile+run hash-check method on file" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "x.txt", .data = "abc" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "x.txt");
    defer std.testing.allocator.free(file_path);

    const query = try std.testing.allocator.print(
        "from file f in '{s}' select f.md5('900150983cd24fb0d6963f7d28e17f72');",
        .{file_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("true\n", got.out);
}

test "compile+run hash-check method respects file window" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "x.txt", .data = "xxabcyy" });

    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);
    const file_path = try tmpFileQueryPath(std.testing.allocator, dir_path, "x.txt");
    defer std.testing.allocator.free(file_path);

    // window "abc" at offset 2, length 3 — same digest as string 'abc'
    const query = try std.testing.allocator.print(
        "from file f in '{s}' select f.offset(2).limit(3).md5('900150983cd24fb0d6963f7d28e17f72');",
        .{file_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("true\n", got.out);
}

test "compile+run hash-check wrong arity reports InvalidMethodArity" {
    // Arrange

    // Act
    const got = try runQuery("from string s in 'abc' select s.md5();");

    // Assert
    try std.testing.expectEqualStrings("wrong number of method arguments", got.err);
}

test "compile+run hash-check on dir reports InvalidMethodReceiver" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(dir_path);

    const query = try std.testing.allocator.print(
        "from dir d in '{s}' select d.md5('00');",
        .{dir_path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid method receiver", got.err);
}

test "compile+run hash-check non-string arg reports TypeMismatch" {
    // Arrange

    // Act
    const got = try runQuery("from string s in 'abc' select s.md5(1);");

    // Assert
    try std.testing.expectEqualStrings("type mismatch in expression or clause", got.err);
}

test "compile+run unknown method reports UnknownMethod" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let o = { a = s, b = s }
        \\select o.nope();
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("unknown method", got.err);
}

test "compile+run json with args reports InvalidMethodArity" {
    // Arrange
    const query =
        \\from string s in 'abc'
        \\let o = { a = s, b = s }
        \\select o.json(true);
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("wrong number of method arguments", got.err);
}

test "compile+run sfv wrong fields reports InvalidMethodFields" {
    // Arrange
    const missing_name =
        \\from string s in 'abc'
        \\let o = { path = '/tmp/x', digest = s.md5 }
        \\select o.sfv();
    ;

    // Act
    const got1 = try runQuery(missing_name);

    // Assert
    try std.testing.expectEqualStrings("record fields do not match method requirements", got1.err);

    const wrong_count =
        \\from string s in 'abc'
        \\let o = { a = s }
        \\select o.sfv();
    ;
    const got2 = try runQuery(wrong_count);
    try std.testing.expectEqualStrings("record fields do not match method requirements", got2.err);
}

test "compile+run regex classes match Cyrillic text" {
    // Arrange
    const query = "from string s in 'привет' where s ~ '^[а-я]+$' select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("привет\n", got.out);
}

test "compile+run regex on a non-UTF-8 byte string is not an error" {
    // Arrange
    const query = "from string s in b'a\\xffb' where s !~ '^a.b$' select s.size;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("3\n", got.out);
}

test "compile+run json keeps a non-UTF-8 string a JSON string" {
    // Arrange
    const query = "from string s in b'a\\xffb' select { s, n = s.size }.json();";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("{\"s\":\"a\u{FFFD}b\",\"n\":3}\n", got.out);
}

test "compile+run bad regex is runtime error" {
    // Arrange
    const query = "from string s in 'abc' where s ~ '[' select s;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("invalid regular expression", got.err);
}

test "compile+run join outer key cannot see join range" {
    // Arrange
    const query =
        \\from string a in 'abc'
        \\join string b in 'abc' on b.size equals b.size
        \\select a;
    ;

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("undefined name", got.err);
}

test "compile+run from string in file is invalid source type" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a.txt", .data = "a" });
    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        "from file f in '{s}/a.txt' from string s in f select s;",
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("source expression type does not match the declared range kind", got.err);
}

test "compile+run offset past EOF on empty file" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "empty", .data = "" });
    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        "from file f in '{s}/empty' select f.offset(1).md5;",
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expect(std.mem.startsWith(u8, got.err, "Offset is greater than file size"));
}

test "compile+run where size filters empty before offset hash" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "empty", .data = "" });
    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        "from file f in '{s}/empty' where f.size > 0 select f.offset(1).md5;",
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("", got.out);
}

test "compile+run terminal group by with Seq items is type mismatch" {
    // Arrange
    const query =
        "from string s in 'abc' group s by s.size;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("type mismatch", got.err);
}

test "compile+run unknown range type is rejected" {
    // Arrange
    const query = "from potato x in 'abc' select x.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expect(std.mem.find(u8, got.err, "unknown range type") != null);
    try std.testing.expectEqualStrings("", got.out);
}

test "compile+run hash range type still restores" {
    // Arrange
    const query = "from hash x in 'D41D8CD98F00B204E9800998ECF8427E' select x.min;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("1\n", got.out);
}

test "compile+run join with literal source over multiple outers" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b", .data = "b" });
    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        \\from dir d in '{s}'
        \\from file f in d
        \\join string s in 'x' on f.size equals s.size
        \\orderby f.path
        \\select f.size;
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("1\n1\n", got.out);
}

test "compile+run join after script into reuses stable source" {
    // Arrange
    var outer = std.testing.tmpDir(.{});
    defer outer.cleanup();
    var inner = std.testing.tmpDir(.{});
    defer inner.cleanup();
    try outer.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try outer.dir.writeFile(state.io, .{ .sub_path = "bb", .data = "bb" });
    try inner.dir.writeFile(state.io, .{ .sub_path = "x", .data = "x" });
    try inner.dir.writeFile(state.io, .{ .sub_path = "yy", .data = "yy" });

    const outer_path = try tmpQueryPath(std.testing.allocator, outer);
    defer std.testing.allocator.free(outer_path);
    const inner_path = try tmpQueryPath(std.testing.allocator, inner);
    defer std.testing.allocator.free(inner_path);

    const query = try std.testing.allocator.print(
        \\from dir id in '{s}' from file jf in id select jf into files;
        \\from dir od in '{s}'
        \\from file of in od
        \\join file jf in files on of.size equals jf.size
        \\orderby of.path
        \\select of.size;
    ,
        .{ inner_path, outer_path },
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("1\n2\n", got.out);
}

test "compile+run join source name shadowed by pipeline is not cached" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "bb", .data = "bb" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const query = try std.testing.allocator.print(
        \\from string _ in 's' select _ into src;
        \\from dir od in '{s}'
        \\from file of in od
        \\from string src in of.name
        \\join string j in src on of.name equals j
        \\orderby of.path
        \\select of.name;
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings("a\nbb\n", got.out);
}

test "compile+run group join env survives let and orderby buffering" {
    // Arrange
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(state.io, .{ .sub_path = "a", .data = "a" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "b", .data = "b" });
    try tmp.dir.writeFile(state.io, .{ .sub_path = "cc", .data = "cc" });

    const path = try tmpQueryPath(std.testing.allocator, tmp);
    defer std.testing.allocator.free(path);

    const a_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "a" });
    defer std.testing.allocator.free(a_path);
    const b_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "b" });
    defer std.testing.allocator.free(b_path);
    const cc_path = try std.Io.Dir.path.join(std.testing.allocator, &.{ path, "cc" });
    defer std.testing.allocator.free(cc_path);

    const query = try std.testing.allocator.print(
        \\from dir od in '{s}'
        \\from file of in od
        \\join file jf in od on of.size equals jf.size into g
        \\let n = g.count()
        \\orderby of.path
        \\select {{ of.path, n }};
    ,
        .{path},
    );
    defer std.testing.allocator.free(query);

    const expect = try std.testing.allocator.print(
        "{s}\n2\n{s}\n2\n{s}\n1\n",
        .{ a_path, b_path, cc_path },
    );
    defer std.testing.allocator.free(expect);

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expectEqualStrings(expect, got.out);
}

test "compile+run File.size counts procfs bytes that stat reports as 0" {
    if (builtin.target.os.tag != .linux) return error.SkipZigTest;

    // Arrange
    const query = "from file f in '/proc/self/status' where f.size > 0 select f.name;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("status\n", got.out);
}

test "compile+run Base64 SHA1 restore preserves knobs and suppresses duplicate digest" {
    // Arrange
    const query = "from hash x in 'QL0AFWMIX8NRZTKeof9cXsvbvu8=' select x.dict('0123456789').min(3).fromBase64().fromBase64().max(3).noProbe().sha1;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    const result_start = std.mem.find(u8, got.out, "Initial string is:") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("Initial string is: 123\n", got.out[result_start..]);
}

test "compile+run Base64 restore returns hex without mutating original binding" {
    // Arrange
    const query = "from hash x in '1B2M2Y8AsgTpgAmY7PhCfg==' let h = x.fromBase64() select { decoded = h.md5 };";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(std.mem.find(u8, got.out, "d41d8cd98f00b204e9800998ecf8427e") != null);
}

test "compile+run Base64 terminal restore prints only runner output" {
    // Arrange
    const query = "from hash x in '1B2M2Y8AsgTpgAmY7PhCfg==' select x.fromBase64().noProbe().md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(std.mem.startsWith(u8, got.out, "\nAttempts: 0 Time "));
    const timing_end = 1 + std.mem.findScalar(u8, got.out[1..], '\n').?;
    try std.testing.expectEqualStrings("Initial string is: Empty string\n", got.out[timing_end + 1 ..]);
}

test "compile+run into preserves Base64 hash settings" {
    // Arrange
    const query = "from hash x in '1B2M2Y8AsgTpgAmY7PhCfg==' select x.fromBase64().noProbe() into h; from string s in 'x' select h.md5;";

    // Act
    const got = try runQuery(query);

    // Assert
    try std.testing.expectEqualStrings("", got.err);
    try std.testing.expect(std.mem.startsWith(u8, got.out, "\nAttempts: 0 Time "));
    const timing_end = 1 + std.mem.findScalar(u8, got.out[1..], '\n').?;
    try std.testing.expectEqualStrings("Initial string is: Empty string\n", got.out[timing_end + 1 ..]);
}

test "compile+run fromBase64 rejects invalid receiver arity and digest" {
    // Arrange
    const cases = .{
        .{ "from string x in 'a' select x.fromBase64();", "invalid method receiver" },
        .{ "from hash x in 'a' select x.fromBase64(1);", "wrong number of method arguments" },
        .{ "from hash x in '!!!!!!!!!!!!!!!!!!!!!!!!' select x.fromBase64().md5;", "invalid hash digest for the selected algorithm" },
        .{ "from hash x in 'YQ==' select x.fromBase64().sha1;", "invalid hash digest for the selected algorithm" },
        .{ "from hash x in '1B2M2Y8AsgTpgAmY7PhCfg==' let h = x.fromBase64() select x.md5;", "invalid hash digest for the selected algorithm" },
    };

    inline for (cases) |case| {
        // Act
        const got = try runQuery(case[0]);

        // Assert
        try std.testing.expectEqualStrings(case[1], got.err);
    }
}
