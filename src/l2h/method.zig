//! Method catalog for `recv.method(args…)` — Record formatters (§4.7),
//! hash-check on File/String (§4.8), Dir walk helpers (§4.6), File
//! hash-window helpers (§4.5), Hash restore knobs (§4.4), and Seq
//! cardinality (§4.9). Analogous to `props.zig` for properties. Receiver
//! may be an identifier or a record literal `{…}`.

const std = @import("std");
const hashes = @import("hashes");
const lib = @import("lib");
const modes = @import("modes");
const value = @import("value.zig");

pub const Error = error{
    InvalidMethodArity,
    InvalidMethodFields,
    TypeMismatch,
    /// Nested JSON deeper than `MAX_JSON_DEPTH` (§4.7).
    JsonTooDeep,
} || std.mem.Allocator.Error || std.Io.Writer.Error;

/// `std.json.Stringify` asserts in Debug/ReleaseSafe past this many nested
/// arrays and objects. Its nesting stack is 256 bits (32 bytes); the next
/// `beginObject` / `beginArray` panics with index 32.
pub const MAX_JSON_DEPTH: u32 = 256;

/// Record formatters. `sfv` / `checksum` look up fields **by name** and always
/// emit a fixed order (independent of declaration order in `{…}`):
/// - `sfv`: requires `name` + one other field → `name    digest` (`hc --sfv`)
/// - `checksum`: requires `path` + one other field → `digest  path` (`hc -c`, two spaces)
pub const Formatter = enum {
    sfv,
    checksum,
    json,
    json_pretty,
    csv,
    spaced,
    tabbed,
};

/// Resolved method kind. Formatters take precedence over hash-check if names collide.
pub const Kind = union(enum) {
    formatter: Formatter,
    /// Algorithm name is the call's method name (`m.name`); arity 1, result `Bool`.
    hash_check,
    /// `Dir.tree()` / `Dir.tree(n)` — same path, depth limit on the Dir (§4.6).
    dir_tree,
    /// `Dir.skipErrors()` — skip unreadable subdirectories while walking (§4.6).
    dir_skip_errors,
    /// `File.offset(n)` — same path, start byte for hashing (§4.5).
    file_offset,
    /// `File.limit(n)` — same path, max bytes to hash from offset (§4.5).
    file_limit,
    /// `Hash.dict(s)` — same digest, new restore alphabet (§4.4).
    hash_dict,
    /// `Hash.min(n)` — same digest, new restore min length (`n ≥ 1`, §4.4).
    hash_min,
    /// `Hash.max(n)` — same digest, new restore max length (`n ≥ 1`, §4.4).
    hash_max,
    /// `Hash.noProbe()` — same digest, skip restore timing probe (§4.4).
    hash_noprobe,
    /// Interpret the Hash digest as Base64 (§4.4).
    hash_from_base64,
    /// `Seq.count()` — number of elements in a materialized sequence (§4.9).
    seq_count,
};

const FORMATTERS = std.StaticStringMap(Formatter).initComptime(.{
    .{ "sfv", .sfv },
    .{ "checksum", .checksum },
    .{ "json", .json },
    .{ "jsonPretty", .json_pretty },
    .{ "csv", .csv },
    .{ "spaced", .spaced },
    .{ "tabbed", .tabbed },
});

const BUILTIN_METHODS = std.StaticStringMap(Kind).initComptime(.{
    .{ "tree", .dir_tree },
    .{ "skipErrors", .dir_skip_errors },
    .{ "offset", .file_offset },
    .{ "limit", .file_limit },
    .{ "dict", .hash_dict },
    .{ "min", .hash_min },
    .{ "max", .hash_max },
    .{ "noProbe", .hash_noprobe },
    .{ "fromBase64", .hash_from_base64 },
    .{ "count", .seq_count },
});

/// Look up a method by name; `null` if unknown.
pub fn lookup(name: []const u8) ?Kind {
    if (FORMATTERS.get(name)) |f| return .{ .formatter = f };
    if (BUILTIN_METHODS.get(name)) |k| return k;
    if (hashes.getHash(name) != null) return .hash_check;
    return null;
}

/// Label field required by pair formatters (`name` for `sfv`, `path` for `checksum`).
pub fn pairLabelField(f: Formatter) ?[]const u8 {
    return switch (f) {
        .sfv => "name",
        .checksum => "path",
        else => null,
    };
}

/// Compile-time / runtime check: pair methods need exactly two fields including the label.
pub fn validatePairFields(f: Formatter, field_names: []const []const u8) Error!void {
    const label = pairLabelField(f) orelse return;
    if (field_names.len != 2) return error.InvalidMethodFields;
    for (field_names) |n| {
        if (std.mem.eql(u8, n, label)) return;
    }
    return error.InvalidMethodFields;
}

/// Whether `f` accepts nested `Record` / `Seq` values (JSON only).
pub fn allowsNestedValues(f: Formatter) bool {
    return switch (f) {
        .json, .json_pretty => true,
        else => false,
    };
}

fn delimiter(f: Formatter) ?[]const u8 {
    return switch (f) {
        .csv => ",",
        .spaced => " ",
        .tabbed => "\t",
        .sfv, .checksum, .json, .json_pretty => null,
    };
}

/// Format `rec` with formatter `f` and evaluated `args`. Returns owned bytes.
pub fn callFormatter(
    gpa: std.mem.Allocator,
    f: Formatter,
    rec: *const value.Record,
    args: []const value.Value,
) Error![]u8 {
    if (args.len != 0) return error.InvalidMethodArity;

    return switch (f) {
        .sfv => try formatSfv(gpa, rec),
        .checksum => try formatChecksum(gpa, rec),
        .csv, .spaced, .tabbed => try joinFields(gpa, rec, delimiter(f).?),
        .json => try formatJson(gpa, rec, false),
        .json_pretty => try formatJson(gpa, rec, true),
    };
}

/// Case-insensitive digest equality for hash-check (§4.8 / §5.3).
pub fn digestsEqual(actual_hex: []const u8, expected: value.Str) bool {
    const actual = value.Str{ .bytes = actual_hex, .is_digest = true };
    return actual.compare(expected) == .eq;
}

fn formatSfv(gpa: std.mem.Allocator, rec: *const value.Record) Error![]u8 {
    const pair = try splitLabeledPair(rec, "name");
    return try joinTwo(gpa, pair.label, pair.other, modes.types.SFV_SEPARATOR);
}

fn formatChecksum(gpa: std.mem.Allocator, rec: *const value.Record) Error![]u8 {
    const pair = try splitLabeledPair(rec, "path");
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    switch (pair.label) {
        .string => |s| try lib.writeChecksumMarker(&out.writer, s.bytes),
        else => {},
    }
    try writeSfvField(&out.writer, pair.other);
    try out.writer.writeAll(modes.types.CHECKSUM_SEPARATOR);
    try writeSfvField(&out.writer, pair.label);
    return try out.toOwnedSlice();
}

const LabeledPair = struct { label: value.Value, other: value.Value };

fn splitLabeledPair(rec: *const value.Record, label_name: []const u8) Error!LabeledPair {
    if (rec.fields.len != 2) return error.InvalidMethodFields;
    const label_val = rec.get(label_name) orelse return error.InvalidMethodFields;
    const other = if (std.mem.eql(u8, rec.fields[0].name, label_name))
        rec.fields[1].value
    else
        rec.fields[0].value;
    return .{ .label = label_val, .other = other };
}

fn joinTwo(gpa: std.mem.Allocator, a: value.Value, b: value.Value, sep: []const u8) Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    try writeSfvField(&out.writer, a);
    try out.writer.writeAll(sep);
    try writeSfvField(&out.writer, b);
    return try out.toOwnedSlice();
}

/// `sfv` / `checksum` fields. A newline in a name or path stays inside the line.
fn writeSfvField(w: *std.Io.Writer, v: value.Value) Error!void {
    switch (v) {
        .string => |s| try lib.writeLineText(w, s.bytes, false),
        else => try v.writeScalar(w),
    }
}

fn joinFields(gpa: std.mem.Allocator, rec: *const value.Record, sep: []const u8) Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    for (rec.fields, 0..) |f, i| {
        if (i > 0) try out.writer.writeAll(sep);
        try f.value.writeScalar(&out.writer);
    }
    return try out.toOwnedSlice();
}

fn formatJson(gpa: std.mem.Allocator, rec: *const value.Record, pretty: bool) Error![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();

    var w: std.json.Stringify = .{
        .writer = &out.writer,
        .options = .{ .whitespace = if (pretty) .indent_2 else .minified },
    };
    try writeJsonRecord(gpa, &w, rec, 0);
    return try out.toOwnedSlice();
}

fn writeJsonRecord(gpa: std.mem.Allocator, w: *std.json.Stringify, rec: *const value.Record, depth: u32) Error!void {
    if (depth >= MAX_JSON_DEPTH) return error.JsonTooDeep;
    try w.beginObject();
    for (rec.fields) |f| {
        try w.objectField(f.name);
        try writeJsonValue(gpa, w, f.value, depth + 1);
    }
    try w.endObject();
}

fn writeJsonValue(gpa: std.mem.Allocator, w: *std.json.Stringify, v: value.Value, depth: u32) Error!void {
    switch (v) {
        .string => |s| try writeJsonString(gpa, w, s.bytes),
        .int => |n| try w.write(n),
        .bool => |b| try w.write(b),
        .record => |rec| try writeJsonRecord(gpa, w, rec, depth),
        .seq => |s| {
            if (depth >= MAX_JSON_DEPTH) return error.JsonTooDeep;
            try w.beginArray();
            for (s.items) |item| try writeJsonValue(gpa, w, item, depth + 1);
            try w.endArray();
        },
        .file, .dir, .hash => return error.TypeMismatch,
    }
}

/// `std.json` writes a slice that is not valid UTF-8 as an array of byte
/// numbers, so the field type would depend on the payload (non-UTF-8 file
/// names, `b'\xff'`). Replace invalid sequences with U+FFFD instead.
fn writeJsonString(gpa: std.mem.Allocator, w: *std.json.Stringify, bytes: []const u8) Error!void {
    if (std.unicode.utf8ValidateSlice(bytes)) return w.write(bytes);
    const lossy = try gpa.print("{f}", .{std.unicode.fmtUtf8(bytes)});
    defer gpa.free(lossy);
    try w.write(lossy);
}

test "lookup kind covers formatters, dir_tree, file window, seq_count, and hash-check" {
    // Arrange

    // Act

    // Assert
    try std.testing.expectEqual(Kind{ .formatter = .sfv }, lookup("sfv").?);
    try std.testing.expectEqual(Kind{ .formatter = .checksum }, lookup("checksum").?);
    try std.testing.expectEqual(Kind{ .formatter = .json }, lookup("json").?);
    try std.testing.expectEqual(Kind{ .formatter = .json_pretty }, lookup("jsonPretty").?);
    try std.testing.expect(lookup("Sfv") == null);
    try std.testing.expectEqual(@as(?Kind, .dir_tree), lookup("tree"));
    try std.testing.expectEqual(@as(?Kind, .dir_skip_errors), lookup("skipErrors"));
    try std.testing.expectEqual(@as(?Kind, .file_offset), lookup("offset"));
    try std.testing.expectEqual(@as(?Kind, .file_limit), lookup("limit"));
    try std.testing.expectEqual(@as(?Kind, .hash_dict), lookup("dict"));
    try std.testing.expectEqual(@as(?Kind, .hash_min), lookup("min"));
    try std.testing.expectEqual(@as(?Kind, .hash_max), lookup("max"));
    try std.testing.expectEqual(@as(?Kind, .hash_noprobe), lookup("noProbe"));
    try std.testing.expectEqual(@as(?Kind, .seq_count), lookup("count"));
    try std.testing.expectEqual(@as(?Kind, .hash_check), lookup("md5"));
    try std.testing.expectEqual(@as(?Kind, .hash_check), lookup("sha1"));
    try std.testing.expect(lookup("nope") == null);
}

test "sfv emits name then digest regardless of field order" {
    // Arrange
    var fields = [_]value.RecordField{
        .{ .name = "crc32", .value = value.Value.plainStr("00000000") },
        .{ .name = "name", .value = value.Value.plainStr("a.txt") },
    };
    var rec: value.Record = .{ .fields = &fields };

    // Act
    const s = try callFormatter(std.testing.allocator, .sfv, &rec, &.{});
    defer std.testing.allocator.free(s);

    // Assert
    try std.testing.expectEqualStrings("a.txt    00000000", s);
}

test "checksum emits digest then path regardless of field order" {
    // Arrange
    var fields = [_]value.RecordField{
        .{ .name = "path", .value = value.Value.plainStr("/tmp/a.txt") },
        .{ .name = "crc32", .value = value.Value.plainStr("00000000") },
    };
    var rec: value.Record = .{ .fields = &fields };

    // Act
    const c = try callFormatter(std.testing.allocator, .checksum, &rec, &.{});
    defer std.testing.allocator.free(c);

    // Assert
    try std.testing.expectEqualStrings("00000000  /tmp/a.txt", c);
}

test "checksum and sfv keep a newline inside the name on one line" {
    // Arrange
    var checksum_fields = [_]value.RecordField{
        .{ .name = "path", .value = value.Value.plainStr("a\nb|c") },
        .{ .name = "crc32", .value = value.Value.plainStr("00000000") },
    };
    var checksum_rec: value.Record = .{ .fields = &checksum_fields };
    var sfv_fields = [_]value.RecordField{
        .{ .name = "name", .value = value.Value.plainStr("a\nb") },
        .{ .name = "crc32", .value = value.Value.plainStr("00000000") },
    };
    var sfv_rec: value.Record = .{ .fields = &sfv_fields };

    // Act
    const checksum = try callFormatter(std.testing.allocator, .checksum, &checksum_rec, &.{});
    defer std.testing.allocator.free(checksum);
    const sfv = try callFormatter(std.testing.allocator, .sfv, &sfv_rec, &.{});
    defer std.testing.allocator.free(sfv);

    // Assert
    try std.testing.expectEqualStrings("\\00000000  a\\nb|c", checksum);
    try std.testing.expectEqualStrings("a\\nb    00000000", sfv);
    try std.testing.expect(std.mem.findScalar(u8, checksum, '\n') == null);
}

test "checksum text mode keeps a leading star or space in the path" {
    // Arrange
    var star_fields = [_]value.RecordField{
        .{ .name = "path", .value = value.Value.plainStr("*foo") },
        .{ .name = "crc32", .value = value.Value.plainStr("00000000") },
    };
    var star_rec: value.Record = .{ .fields = &star_fields };
    var space_fields = [_]value.RecordField{
        .{ .name = "path", .value = value.Value.plainStr(" foo") },
        .{ .name = "crc32", .value = value.Value.plainStr("00000000") },
    };
    var space_rec: value.Record = .{ .fields = &space_fields };

    // Act
    const star = try callFormatter(std.testing.allocator, .checksum, &star_rec, &.{});
    defer std.testing.allocator.free(star);
    const space = try callFormatter(std.testing.allocator, .checksum, &space_rec, &.{});
    defer std.testing.allocator.free(space);

    // Assert
    try std.testing.expectEqualStrings("00000000  *foo", star);
    try std.testing.expectEqualStrings("00000000   foo", space);
}

test "checksum marks an escaped backslash in GNU format" {
    // Arrange
    var fields = [_]value.RecordField{
        .{ .name = "path", .value = value.Value.plainStr("a\\b") },
        .{ .name = "crc32", .value = value.Value.plainStr("00000000") },
    };
    var rec: value.Record = .{ .fields = &fields };

    // Act
    const checksum = try callFormatter(std.testing.allocator, .checksum, &rec, &.{});
    defer std.testing.allocator.free(checksum);

    // Assert
    const expected = if (comptime @import("builtin").target.os.tag == .windows)
        "00000000  a\\b"
    else
        "\\00000000  a\\\\b";
    try std.testing.expectEqualStrings(expected, checksum);
}

test "sfv rejects missing name field" {
    // Arrange
    var fields = [_]value.RecordField{
        .{ .name = "path", .value = value.Value.plainStr("/tmp/a.txt") },
        .{ .name = "crc32", .value = value.Value.plainStr("00000000") },
    };
    var rec: value.Record = .{ .fields = &fields };

    // Act

    // Assert
    try std.testing.expectError(error.InvalidMethodFields, callFormatter(std.testing.allocator, .sfv, &rec, &.{}));
}

test "json and jsonPretty" {
    // Arrange
    var fields = [_]value.RecordField{
        .{ .name = "a", .value = value.Value.plainStr("x") },
        .{ .name = "n", .value = .{ .int = 1 } },
    };
    var rec: value.Record = .{ .fields = &fields };

    // Act
    const compact = try callFormatter(std.testing.allocator, .json, &rec, &.{});
    defer std.testing.allocator.free(compact);

    // Assert
    try std.testing.expectEqualStrings("{\"a\":\"x\",\"n\":1}", compact);

    const pretty = try callFormatter(std.testing.allocator, .json_pretty, &rec, &.{});
    defer std.testing.allocator.free(pretty);
    try std.testing.expectEqualStrings("{\n  \"a\": \"x\",\n  \"n\": 1\n}", pretty);
}

fn nestedJson(gpa: std.mem.Allocator, n: usize, seqs: bool) !value.Value {
    var current: value.Value = .{ .int = 1 };
    for (0..n) |_| {
        if (seqs) {
            const items = try gpa.alloc(value.Value, 1);
            items[0] = current;
            const seq = try gpa.create(value.Seq);
            seq.* = .{ .items = items };
            current = .{ .seq = seq };
        } else {
            const fields = try gpa.alloc(value.RecordField, 1);
            fields[0] = .{ .name = "t", .value = current };
            const rec = try gpa.create(value.Record);
            rec.* = .{ .fields = fields };
            current = .{ .record = rec };
        }
    }
    return current;
}

fn freeNestedJson(gpa: std.mem.Allocator, v: value.Value) void {
    var cur = v;
    while (true) {
        switch (cur) {
            .record => |rec| {
                const inner = rec.fields[0].value;
                gpa.free(rec.fields);
                gpa.destroy(rec);
                cur = inner;
            },
            .seq => |s| {
                const inner = s.items[0];
                gpa.free(s.items);
                gpa.destroy(s);
                cur = inner;
            },
            else => return,
        }
    }
}

test "json accepts MAX_JSON_DEPTH records and rejects one more" {
    // Arrange
    const gpa = std.testing.allocator;
    const ok_v = try nestedJson(gpa, MAX_JSON_DEPTH, false);
    defer freeNestedJson(gpa, ok_v);
    const deep_v = try nestedJson(gpa, MAX_JSON_DEPTH + 1, false);
    defer freeNestedJson(gpa, deep_v);

    // Act
    const ok = try callFormatter(gpa, .json, ok_v.record, &.{});
    defer gpa.free(ok);
    const err = callFormatter(gpa, .json, deep_v.record, &.{});

    // Assert
    try std.testing.expect(std.mem.startsWith(u8, ok, "{\"t\":"));
    try std.testing.expectError(error.JsonTooDeep, err);
}

test "json rejects a sequence nested past MAX_JSON_DEPTH" {
    // Arrange: the outer record is one level, so 255 nested sequences stay
    // inside the limit and 256 cross it.
    const gpa = std.testing.allocator;
    const inner = try nestedJson(gpa, MAX_JSON_DEPTH - 1, true);
    defer freeNestedJson(gpa, inner);
    var ok_fields = [_]value.RecordField{.{ .name = "a", .value = inner }};
    var ok_rec: value.Record = .{ .fields = &ok_fields };
    const too_deep = try nestedJson(gpa, MAX_JSON_DEPTH, true);
    defer freeNestedJson(gpa, too_deep);
    var deep_fields = [_]value.RecordField{.{ .name = "a", .value = too_deep }};
    var deep_rec: value.Record = .{ .fields = &deep_fields };

    // Act
    const ok = try callFormatter(gpa, .json, &ok_rec, &.{});
    defer gpa.free(ok);
    const err = callFormatter(gpa, .json, &deep_rec, &.{});

    // Assert
    try std.testing.expect(std.mem.startsWith(u8, ok, "{\"a\":["));
    try std.testing.expectError(error.JsonTooDeep, err);
}

test "json nests records and sequences" {
    // Arrange
    var inner_fields = [_]value.RecordField{
        .{ .name = "md5", .value = value.Value.plainStr("aa") },
    };
    var inner: value.Record = .{ .fields = &inner_fields };
    var items = [_]value.Value{value.Value.plainStr("x")};
    var seq: value.Seq = .{ .items = &items };
    var outer_fields = [_]value.RecordField{
        .{ .name = "path", .value = value.Value.plainStr("/a") },
        .{ .name = "hashes", .value = .{ .record = &inner } },
        .{ .name = "tags", .value = .{ .seq = &seq } },
    };
    var outer: value.Record = .{ .fields = &outer_fields };

    // Act
    const s = try callFormatter(std.testing.allocator, .json, &outer, &.{});
    defer std.testing.allocator.free(s);

    // Assert
    try std.testing.expectEqualStrings(
        "{\"path\":\"/a\",\"hashes\":{\"md5\":\"aa\"},\"tags\":[\"x\"]}",
        s,
    );
}

test "delimited joins" {
    // Arrange
    var fields = [_]value.RecordField{
        .{ .name = "a", .value = value.Value.plainStr("one") },
        .{ .name = "b", .value = value.Value.plainStr("two") },
    };
    var rec: value.Record = .{ .fields = &fields };

    // Act
    const csv = try callFormatter(std.testing.allocator, .csv, &rec, &.{});
    defer std.testing.allocator.free(csv);

    // Assert
    try std.testing.expectEqualStrings("one,two", csv);
    const sp = try callFormatter(std.testing.allocator, .spaced, &rec, &.{});
    defer std.testing.allocator.free(sp);
    try std.testing.expectEqualStrings("one two", sp);
    const tb = try callFormatter(std.testing.allocator, .tabbed, &rec, &.{});
    defer std.testing.allocator.free(tb);
    try std.testing.expectEqualStrings("one\ttwo", tb);
}

test "sfv rejects wrong field count" {
    // Arrange
    var fields = [_]value.RecordField{
        .{ .name = "a", .value = value.Value.plainStr("x") },
    };
    var rec: value.Record = .{ .fields = &fields };

    // Act

    // Assert
    try std.testing.expectError(error.InvalidMethodFields, callFormatter(std.testing.allocator, .sfv, &rec, &.{}));
}

test "digestsEqual is case-insensitive" {
    // Arrange

    // Act

    // Assert
    try std.testing.expect(digestsEqual("abc", value.Str{ .bytes = "ABC", .is_digest = false }));
    try std.testing.expect(!digestsEqual("abc", value.Str{ .bytes = "abd", .is_digest = false }));
}

test "json writes a non-UTF-8 string as a string with replacement characters" {
    // Arrange
    // Linux file names may hold any bytes; the field must stay a JSON string.
    var items = [_]value.Value{value.Value.plainStr("\xc3")};
    var seq: value.Seq = .{ .items = &items };
    var fields = [_]value.RecordField{
        .{ .name = "name", .value = value.Value.plainStr("a\xffb") },
        .{ .name = "tags", .value = .{ .seq = &seq } },
    };
    var rec: value.Record = .{ .fields = &fields };

    // Act
    const s = try callFormatter(std.testing.allocator, .json, &rec, &.{});
    defer std.testing.allocator.free(s);

    // Assert
    try std.testing.expectEqualStrings("{\"name\":\"a\u{FFFD}b\",\"tags\":[\"\u{FFFD}\"]}", s);
}
