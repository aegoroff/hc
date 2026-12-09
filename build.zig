const std = @import("std");
const builtin = @import("builtin");
const Translator = @import("translate_c").Translator;

pub fn build(b: *std.Build) void {
    const target = resolveTarget(b);
    const optimize = b.standardOptimizeOption(.{});
    const strip = optimize != .debug;

    const crypto_lib = addCryptoLib(b, target, optimize);
    const bf_lib = addBfLib(b, target, optimize);

    const yazap = b.dependency("yazap", .{});

    const version_opt = b.option([]const u8, "version", "Application version") orelse @import("build.zig.zon").version;
    // CUDA / OpenCL: native Windows and Linux gnu only. musl / macOS / cross-arch
    // use the CPU stub — toolkit artefacts match the host, not a cross triple.
    const cuda_opt = b.option(bool, "cuda", "Link CUDA when nvcc is available (native Windows / Linux gnu only)");
    const opencl_opt = b.option(bool, "opencl", "Enable OpenCL GPU backend (Linux gnu / Windows; may combine with CUDA)");
    const gpu_eligible = targetSupportsGpuBackend(target);
    warnGpuFlagIfIgnored(target, cuda_opt, gpu_eligible, "cuda");
    warnGpuFlagIfIgnored(target, opencl_opt, gpu_eligible, "opencl");
    // Defaults: on when eligible. -Dcuda=false / -Dopencl=false opts out.
    const want_cuda = gpuBackendWanted(cuda_opt, gpu_eligible);
    const want_opencl = gpuBackendWanted(opencl_opt, gpu_eligible);
    const enable_opencl = want_opencl;
    const enable_cuda = want_cuda and nvccAvailable(b);
    // Missing nvcc: warn and fall back (OpenCL-only when enabled, CPU stub otherwise).
    if (want_cuda and !enable_cuda) reportMissingNvcc(enable_opencl);

    const options = b.addOptions();
    options.addOption([]const u8, "version", version_opt);
    options.addOption(bool, "enable_cuda", enable_cuda);
    options.addOption(bool, "enable_opencl", enable_opencl);
    const build_options_mod = options.createModule();

    const gpu_lib = addGpuLib(b, target, optimize, enable_cuda, enable_opencl);

    // C headers → Zig modules via the translate-c package (replaces the
    // removed @cImport and the deprecated b.addTranslateC).
    // Pattern mirrors grok / l2h: umbrella .h + include paths + defineCMacro.
    const translate_c_dep = b.dependency("translate_c", .{});
    const translate_hashes = translateC(translate_c_dep, "hashes_c", b.path("src/hc/hashes_c.h"), target, optimize);
    translate_hashes.addIncludePath(b.path("src/srclib"));
    translate_hashes.addIncludePath(b.path(opensslPath(b, target, "include")));
    translate_hashes.defineCMacro("OPENSSL_API_COMPAT", "0x10100000L");
    const hashes_c_mod = translate_hashes.mod;

    const translate_ltc = translateC(translate_c_dep, "ltc_c", b.path("src/hc/ltc_c.h"), target, optimize);
    translate_ltc.addIncludePath(b.path("src/libtomcrypt/src/headers"));
    const ltc_c_mod = translate_ltc.mod;

    const translate_bf = translateC(translate_c_dep, "bf_core", b.path("src/hc/bf_core.h"), target, optimize);
    translate_bf.addIncludePath(b.path("src/hc"));
    translate_bf.addIncludePath(b.path("src/abi"));
    const bf_c_mod = translate_bf.mod;

    // Canonical GPU ABI + per-algorithm CUDA/stub entry points, surfaced to
    // gpu.zig so the Zig-side structs/externs mirror a single C source
    // (src/abi/gpu_abi.h) instead of a hand-maintained third copy.
    const translate_gpu = translateC(translate_c_dep, "gpu_c", b.path("src/hc/gpu_c.h"), target, optimize);
    translate_gpu.addIncludePath(b.path("src/abi"));
    const gpu_c_mod = translate_gpu.mod;

    const lib_mod = b.addModule("lib", .{
        .root_source_file = b.path("src/hc/lib.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
    lib_mod.addImport("build_options", build_options_mod);

    const gpu_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/gpu.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    gpu_mod.linkLibrary(gpu_lib);
    gpu_mod.addImport("c", gpu_c_mod);
    gpu_mod.addImport("build_options", build_options_mod);
    if (enable_cuda) attachCudaArchive(b, gpu_mod);
    if (enable_opencl) attachOpenclRuntime(gpu_mod);

    const hash_catalog_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/hash_catalog.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
    const hash_catalog_tests = b.addTest(.{ .name = "hash_catalog_tests", .root_module = hash_catalog_mod });
    const run_hash_catalog_tests = b.addRunArtifact(hash_catalog_tests);

    // C-free types shared by the modes and the l2h fuzz stub.
    const types_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/types.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
    types_mod.addImport("lib", lib_mod);
    types_mod.addImport("hash_catalog", hash_catalog_mod);
    const types_tests = b.addTest(.{ .name = "types_tests", .root_module = types_mod });
    const run_types_tests = b.addRunArtifact(types_tests);

    const hashes_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/hashes.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    hashes_mod.linkLibrary(crypto_lib);
    linkOpenSslCrypto(b, hashes_mod, target);
    hashes_mod.addImport("c", hashes_c_mod);
    hashes_mod.addImport("ltc", ltc_c_mod);
    hashes_mod.addImport("lib", lib_mod);
    hashes_mod.addImport("hash_catalog", hash_catalog_mod);

    const hashes_tests = b.addTest(.{ .name = "hashes_tests", .root_module = hashes_mod });
    const run_hashes_tests = b.addRunArtifact(hashes_tests);

    const lib_tests = b.addTest(.{ .name = "lib_tests", .root_module = lib_mod });
    const run_lib_tests = b.addRunArtifact(lib_tests);

    // Reusable bf module so hc and tests can @import("bf") without re-deriving wiring.
    const bf_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/bf.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    bf_mod.linkLibrary(crypto_lib);
    bf_mod.linkLibrary(bf_lib);
    bf_mod.addImport("c", bf_c_mod);
    bf_mod.addImport("lib", lib_mod);
    bf_mod.addImport("hashes", hashes_mod);
    bf_mod.addImport("gpu", gpu_mod);
    bf_mod.linkLibrary(gpu_lib);
    linkUnixLibs(bf_mod, target);

    const bf_tests = b.addTest(.{ .name = "bf_tests", .root_module = bf_mod });
    const run_bf_tests = b.addRunArtifact(bf_tests);

    const bf_prepare_failure_test = b.addExecutable(.{
        .name = "bf_prepare_failure_test",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    bf_prepare_failure_test.root_module.addIncludePath(b.path("src/abi"));
    bf_prepare_failure_test.root_module.addIncludePath(b.path("src/hc"));
    bf_prepare_failure_test.root_module.addCSourceFile(.{
        .file = b.path("src/tests/bf_prepare_failure_test.c"),
        .flags = &.{ "-Wall", "-Wextra", "-UNDEBUG" },
    });
    bf_prepare_failure_test.root_module.linkLibrary(bf_lib);
    const run_bf_prepare_failure_test = b.addRunArtifact(bf_prepare_failure_test);

    const bf_gpu_bounds_test = b.addExecutable(.{
        .name = "bf_gpu_bounds_test",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    bf_gpu_bounds_test.root_module.addIncludePath(b.path("src/abi"));
    bf_gpu_bounds_test.root_module.addIncludePath(b.path("src/hc"));
    bf_gpu_bounds_test.root_module.addCSourceFile(.{
        .file = b.path("src/tests/bf_gpu_bounds_test.c"),
        .flags = &.{ "-Wall", "-Wextra", "-UNDEBUG" },
    });
    bf_gpu_bounds_test.root_module.linkLibrary(bf_lib);
    const run_bf_gpu_bounds_test = b.addRunArtifact(bf_gpu_bounds_test);

    const bf_run_failure_test = b.addExecutable(.{
        .name = "bf_run_failure_test",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    bf_run_failure_test.root_module.addIncludePath(b.path("src/abi"));
    bf_run_failure_test.root_module.addIncludePath(b.path("src/hc"));
    bf_run_failure_test.root_module.addIncludePath(b.path("src/opencl"));
    bf_run_failure_test.root_module.addCSourceFile(.{
        .file = b.path("src/tests/bf_run_failure_test.c"),
        .flags = &.{ "-Wall", "-Wextra", "-Wno-unused-parameter", "-UNDEBUG" },
    });
    bf_run_failure_test.root_module.addCSourceFile(.{
        .file = b.path("src/opencl/ocl_common.c"),
        .flags = &.{"-Wall"},
    });
    bf_run_failure_test.root_module.linkLibrary(bf_lib);
    const run_bf_run_failure_test = b.addRunArtifact(bf_run_failure_test);

    const modes_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/modes.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    modes_mod.linkLibrary(crypto_lib);
    modes_mod.linkLibrary(gpu_lib);
    modes_mod.addImport("lib", lib_mod);
    modes_mod.addImport("hashes", hashes_mod);
    modes_mod.addImport("bf", bf_mod);
    modes_mod.addImport("types", types_mod);

    const modes_tests = b.addTest(.{ .name = "modes_tests", .root_module = modes_mod });
    const run_modes_tests = b.addRunArtifact(modes_tests);

    const test_step = b.step("test", "Run unit tests");

    buildHc(
        b,
        target,
        optimize,
        strip,
        crypto_lib,
        bf_lib,
        gpu_lib,
        lib_mod,
        hashes_mod,
        modes_mod,
        bf_mod,
        gpu_mod,
        yazap,
        build_options_mod,
        test_step,
        enable_cuda,
        enable_opencl,
    );
    buildL2h(b, target, optimize, lib_mod, hashes_mod, modes_mod, hash_catalog_mod, types_mod, yazap, build_options_mod, test_step, enable_cuda);

    test_step.dependOn(&run_lib_tests.step);
    test_step.dependOn(&run_hashes_tests.step);
    test_step.dependOn(&run_hash_catalog_tests.step);
    test_step.dependOn(&run_types_tests.step);
    test_step.dependOn(&run_bf_tests.step);
    test_step.dependOn(&run_bf_prepare_failure_test.step);
    test_step.dependOn(&run_bf_gpu_bounds_test.step);
    test_step.dependOn(&run_bf_run_failure_test.step);
    test_step.dependOn(&run_modes_tests.step);
    const gpu_tests = b.addTest(.{ .root_module = gpu_mod, .name = "gpu_tests" });
    const run_gpu_tests = b.addRunArtifact(gpu_tests);
    test_step.dependOn(&run_gpu_tests.step);

    // Brute-force crack matrix (src/tests/brute_force_test.zig).
    // Links bf_core + lib helpers and imports the reusable bf module so its
    // lib/hashes/gpu deps resolve.
    const bf_gtest_mod = b.createModule(.{
        .root_source_file = b.path("src/tests/brute_force_test.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    bf_gtest_mod.linkLibrary(crypto_lib);
    bf_gtest_mod.linkLibrary(bf_lib);
    bf_gtest_mod.linkLibrary(gpu_lib);
    bf_gtest_mod.addImport("lib", lib_mod);
    bf_gtest_mod.addImport("hashes", hashes_mod);
    bf_gtest_mod.addImport("gpu", gpu_mod);
    bf_gtest_mod.addImport("bf", bf_mod);
    linkUnixLibs(bf_gtest_mod, target);
    const bf_gtest = b.addTest(.{ .name = "bf_gtest", .root_module = bf_gtest_mod });
    const run_bf_gtest = b.addRunArtifact(bf_gtest);
    test_step.dependOn(&run_bf_gtest.step);
}

// External C dependency layouts differ by target:
//   Unix: scripts/build_external_libs.sh installs per triple under
//         external_lib/lib/openssl-${arch}-${os}-${abi}/ (lib/libcrypto.a)
//   Windows: scripts/build_external_libs.ps1 -> external_lib/openssl/...

/// Path under the OpenSSL install root for this target. `sub` is a relative
/// suffix (e.g. "include", "lib", "lib/libcrypto.a") joined onto the root.
fn opensslPath(b: *std.Build, target: std.Build.ResolvedTarget, sub: []const u8) []const u8 {
    const t = target.result;
    const root = if (t.os.tag == .windows)
        "external_lib/openssl"
    else blk: {
        const os = switch (t.os.tag) {
            .linux => "linux",
            .macos => "macos",
            .freebsd => "freebsd",
            else => @tagName(t.os.tag),
        };
        break :blk b.fmt("external_lib/lib/openssl-{s}-{s}-{s}", .{
            @tagName(t.cpu.arch),
            os,
            @tagName(t.abi),
        });
    };
    return b.pathJoin(&.{ root, sub });
}

/// pthread/dl/m — needed by bf/hc on non-Windows (OpenSSL asm, math, dlopen).
fn linkUnixLibs(mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    switch (target.result.os.tag) {
        .windows => {},
        .macos => {
            // libSystem provides pthread / dl / m.
        },
        .freebsd => {
            // dl* lives in libc on FreeBSD; no separate -ldl.
            mod.linkSystemLibrary("pthread", .{});
            mod.linkSystemLibrary("m", .{});
        },
        else => {
            mod.linkSystemLibrary("pthread", .{});
            mod.linkSystemLibrary("dl", .{});
            mod.linkSystemLibrary("m", .{});
        },
    }
}

fn linkOpenSslCrypto(b: *std.Build, mod: *std.Build.Module, target: std.Build.ResolvedTarget) void {
    mod.addLibraryPath(b.path(opensslPath(b, target, "lib")));
    // Prefer the explicit archive so Zig does not pick up a shared system
    // libcrypto. OpenSSL digests (and their asm) come from this static build.
    const lib_name = if (target.result.os.tag == .windows) "libcrypto.lib" else "libcrypto.a";
    mod.addObjectFile(b.path(opensslPath(b, target, b.fmt("lib/{s}", .{lib_name}))));
    switch (target.result.os.tag) {
        // libcrypto.a needs these on ELF (cpuid / threads / dlopen providers).
        // On Darwin they live in libSystem; a separate -ldl is not available.
        // FreeBSD: pthread only — dl* is in libc.
        .linux => {
            mod.linkSystemLibrary("pthread", .{});
            mod.linkSystemLibrary("dl", .{});
        },
        .freebsd => {
            mod.linkSystemLibrary("pthread", .{});
        },
        else => {},
    }
}

// Pin glibc low so release binaries run on common LTS distros (Ubuntu 18.04+
// has 2.27, Debian 10+ has 2.28, RHEL 8+ has 2.17). 2.17 was verified to build
// and run with only GLIBC_2.17 symbols; the earlier 2.38 pin (added to dodge a
// gcc16 SFrame relocation issue that no longer reproduces) needlessly raised
// the runtime floor and broke Ubuntu 22.04 / Debian 12 / RHEL 9.
const pinned_glibc: std.Target.Query.SemanticVersion = .{
    .major = 2,
    .minor = 17,
    .patch = 0,
};

fn materializeHostTriple(query: *std.Target.Query) void {
    if (query.cpu_arch == null) query.cpu_arch = builtin.target.cpu.arch;
    if (query.os_tag == null) query.os_tag = builtin.target.os.tag;
    if (query.abi == null) query.abi = builtin.target.abi;
}

fn needsHostTripleMaterialization(query: std.Target.Query) bool {
    if (query.cpu_arch != null or query.os_tag != null) return false;
    return switch (query.cpu_model) {
        .native, .explicit => true,
        .baseline, .determined_by_arch_os => false,
    };
}

fn resolveTarget(b: *std.Build) std.Build.ResolvedTarget {
    // Native default: MSVC ABI on Windows (prebuilt COFF .lib artifacts under
    // external_lib/), GNU ABI + pinned glibc 2.17 elsewhere. An explicit
    // -Dtarget=… passed by linux_build.sh / windows_build.ps1 overrides both.
    const default_abi: std.Target.Abi = if (builtin.target.os.tag == .windows) .msvc else .gnu;
    const default_target: std.Target.Query = .{
        .abi = default_abi,
        // glibc_version is intentionally left null here: pinning it would
        // serialize as `.2.17` into the resolved triple, which is an invalid
        // ABI-version suffix for the MSVC target. The linux+gnu pin is applied
        // conditionally further below.
    };

    var query = b.standardTargetOptionsQueryOnly(.{
        .default_target = default_target,
    });

    if (needsHostTripleMaterialization(query)) {
        materializeHostTriple(&query);
    }

    // `-march=haswell` for x86_64: enables SSE4.2/crc32 used by crc32.c's HW
    // CRC32C path. Only replace the portable baseline default — honor
    // `-Dcpu=…` (e.g. Windows core2 portable builds).
    // aarch64-macos defaults to apple_m1 (Apple Silicon baseline for M1+).
    // aarch64-linux baseline adds +crc (near-universal ARMv8 CRC for crc32c).
    const arch = query.cpu_arch orelse builtin.target.cpu.arch;
    const os = query.os_tag orelse builtin.target.os.tag;
    if (arch == .x86_64) {
        switch (query.cpu_model) {
            .baseline, .determined_by_arch_os => {
                query.cpu_model = .{ .explicit = &std.Target.x86.cpu.haswell };
            },
            .native, .explicit => {},
        }
    } else if (arch == .aarch64 and os == .macos) {
        switch (query.cpu_model) {
            .baseline, .determined_by_arch_os => {
                query.cpu_model = .{ .explicit = &std.Target.aarch64.cpu.apple_m1 };
            },
            .native, .explicit => {},
        }
    } else if (arch == .aarch64 and os == .linux) {
        switch (query.cpu_model) {
            .baseline, .determined_by_arch_os => {
                query.cpu_features_add = std.Target.aarch64.featureSet(&.{.crc});
            },
            .native, .explicit => {},
        }
    }

    if (query.glibc_version == null and os == .linux) {
        const abi = query.abi orelse builtin.target.abi;
        if (abi.isGnu()) {
            query.glibc_version = pinned_glibc;
        }
    }

    return b.resolveTargetQuery(query);
}

fn addCryptoLib(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
) *std.Build.Step.Compile {
    const srclib = "src/srclib";
    const tomcrypt = "src/libtomcrypt";

    const lib = b.addLibrary(.{
        .name = "hc-crypto",
        .linkage = .static,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            // Zig defaults can leave -fsanitize-c on C objects even in
            // ReleaseFast; that tanks hash throughput (~3–10×).
            .sanitize_c = .off,
        }),
    });

    const mod = lib.root_module;
    mod.addIncludePath(b.path(srclib));
    mod.addIncludePath(b.path(tomcrypt ++ "/src/headers"));
    mod.addIncludePath(b.path(opensslPath(b, target, "include")));
    mod.addCMacro("BLAKE3_NO_AVX512", "1");
    // Portable Blake3 on non-x86 (no SSE/AVX asm; no NEON kernels linked).
    if (target.result.cpu.arch != .x86_64) {
        mod.addCMacro("BLAKE3_USE_NEON", "0");
    }
    // Allow OpenSSL 3+ deprecated low-level digests (MD5/SHA*/RIPEMD160/WHIRLPOOL).
    mod.addCMacro("OPENSSL_API_COMPAT", "0x10100000L");

    const sph_sources = [_][]const u8{
        "byte_order.c",
        "crc32.c",
        "edonr.c",
        "gost.c",
        "gost12.c",
        "haval.c",
        "md2.c",
        "md4.c",
        "ripemd.c",
        "snefru.c",
        "tiger.c",
        "tth.c",
        "blake3.c",
        "blake3_dispatch.c",
        "blake3_portable.c",
    };
    const tomcrypt_sources = [_][]const u8{
        "hashes/rmd256.c",
        "hashes/rmd320.c",
        "misc/crypt/crypt_argchk.c",
        "misc/zeromem.c",
    };

    const is_x86_64 = target.result.cpu.arch == .x86_64;
    const is_windows = target.result.os.tag == .windows;

    // -O3 is not always implied for C objs in every Zig version.
    const flags: []const []const u8 = if (is_windows)
        &.{ "-Wall", "-O3", "-fno-sanitize=undefined", "-DLTC_NO_ROLC" }
    else
        &.{ "-Wall", "-O3", "-fno-sanitize=undefined", "-pthread", "-DLTC_NO_ROLC" };

    mod.addCSourceFiles(.{ .root = b.path(srclib), .files = &sph_sources, .flags = flags });
    mod.addCSourceFiles(.{ .root = b.path(tomcrypt ++ "/src"), .files = &tomcrypt_sources, .flags = flags });

    // Hand-written SIMD kernels (unix gas).
    if (is_x86_64 and !is_windows) {
        const asm_sources = [_][]const u8{
            "blake3_avx2_x86-64_unix.S",
            "blake3_sse2_x86-64_unix.S",
            "blake3_sse41_x86-64_unix.S",
        };
        for (asm_sources) |s| {
            mod.addAssemblyFile(b.path(b.fmt("{s}/{s}", .{ srclib, s })));
        }
    } else if (is_x86_64 and is_windows) {
        // MSVC/COFF target: the unix .S kernels don't assemble, so compile the
        // intrinsic C kernels instead. AVX512 stays off via BLAKE3_NO_AVX512.
        //
        // Only emit kernels whose ISA is in the *module* CPU features: under
        // `-Dcpu=core2`, per-file `-mavx2`/`-msse4.1` do not override `-mcpu
        // core2` on windows-msvc (always_inline / builtin target-feature
        // errors). Haswell keeps avx2+sse41+sse2; core2 keeps sse2 only.
        const feats = target.result.cpu.features;
        const has_avx2 = std.Target.x86.featureSetHas(feats, .avx2);
        const has_sse41 = std.Target.x86.featureSetHas(feats, .sse4_1);
        const has_sse2 = std.Target.x86.featureSetHas(feats, .sse2);
        if (!has_avx2) mod.addCMacro("BLAKE3_NO_AVX2", "1");
        if (!has_sse41) mod.addCMacro("BLAKE3_NO_SSE41", "1");
        if (!has_sse2) mod.addCMacro("BLAKE3_NO_SSE2", "1");

        const simd = [_]struct {
            file: []const u8,
            flags: []const []const u8,
            enabled: bool,
        }{
            .{ .file = "blake3_avx2.c", .flags = &.{ "-O3", "-fno-sanitize=undefined", "-mavx2" }, .enabled = has_avx2 },
            .{ .file = "blake3_sse41.c", .flags = &.{ "-O3", "-fno-sanitize=undefined", "-msse4.1" }, .enabled = has_sse41 },
            .{ .file = "blake3_sse2.c", .flags = &.{ "-O3", "-fno-sanitize=undefined", "-msse2" }, .enabled = has_sse2 },
        };
        for (simd) |e| {
            if (!e.enabled) continue;
            mod.addCSourceFile(.{
                .file = b.path(b.fmt("{s}/{s}", .{ srclib, e.file })),
                .flags = e.flags,
            });
        }
    }

    return lib;
}

/// Pool-free brute-force core (`bf_core.c`). Kept out of `hc-crypto` so
/// targets like `l2h` that already ship a tiny C surface don't collide.
fn addBfLib(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
) *std.Build.Step.Compile {
    const lib = b.addLibrary(.{
        .name = "hc-bf",
        .linkage = .static,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .sanitize_c = .off,
        }),
    });

    const mod = lib.root_module;
    mod.addIncludePath(b.path("src/libtomcrypt/src/headers"));
    mod.addIncludePath(b.path("src/abi"));
    mod.addIncludePath(b.path("src/hc"));
    mod.addCMacro("LTC_NO_ROLC", "1");

    const sources = [_][]const u8{
        "src/hc/bf_core.c",
    };

    const is_windows = target.result.os.tag == .windows;
    const flags: []const []const u8 = if (is_windows)
        &.{ "-Wall", "-O3", "-fno-sanitize=undefined" }
    else
        &.{ "-Wall", "-O3", "-fno-sanitize=undefined", "-pthread" };

    mod.addCSourceFiles(.{
        .files = &sources,
        .flags = flags,
    });

    return lib;
}

/// Extra directories (beyond PATH) where `nvcc` may live.
/// Prefers `CUDA_PATH` / `CUDA_HOME`, then NVIDIA versioned vars
/// (`CUDA_PATH_V13_2`, … — often set when `CUDA_PATH` itself is not), then
/// common install locations. PATH is already searched by findProgram before
/// these extras.
fn cudaBinSearchPaths(b: *std.Build) []const []const u8 {
    var buf: [24][]const u8 = undefined;
    var n: usize = 0;

    if (b.graph.environ_map.get("CUDA_PATH")) |cuda_path| {
        buf[n] = b.pathJoin(&.{ cuda_path, "bin" });
        n += 1;
    }
    if (b.graph.environ_map.get("CUDA_HOME")) |cuda_home| {
        buf[n] = b.pathJoin(&.{ cuda_home, "bin" });
        n += 1;
    }

    switch (builtin.target.os.tag) {
        .linux => {
            if (n < buf.len) {
                buf[n] = "/opt/cuda/bin";
                n += 1;
            }
            if (n < buf.len) {
                buf[n] = "/usr/local/cuda/bin";
                n += 1;
            }
        },
        .windows => {
            // Versioned installer vars (CUDA_PATH_V13_2 etc.). Lower priority than the
            // unversioned CUDA_PATH / CUDA_HOME so an explicit current-toolkit pin wins.
            for (b.graph.environ_map.keys(), b.graph.environ_map.values()) |key, value| {
                if (n >= buf.len) break;
                if (key.len <= "CUDA_PATH_V".len) continue;
                if (!std.mem.startsWith(u8, key, "CUDA_PATH_V")) continue;
                buf[n] = b.pathJoin(&.{ value, "bin" });
                n += 1;
            }
        },
        // macOS (and others): only CUDA_PATH / CUDA_HOME above — target GPU
        // backends are Windows / Linux gnu only (`targetSupportsGpuBackend`).
        else => {},
    }

    return b.allocator.dupe([]const u8, buf[0..n]) catch @panic("OOM");
}

/// Locates `nvcc` on PATH, then under CUDA toolkit bin dirs from env/defaults.
fn findNvcc(b: *std.Build) ?[]const u8 {
    if (b.findProgram(.{ .names = &.{"nvcc"} })) |found| return found;
    const io = b.graph.io;
    for (cudaBinSearchPaths(b)) |bin_dir| {
        const candidate = b.pathJoin(&.{ bin_dir, "nvcc" });
        std.Io.Dir.cwd().access(io, candidate, .{}) catch continue;
        return candidate;
    }
    return null;
}

fn cudaLibDirForRoot(b: *std.Build, root: []const u8) []const u8 {
    return switch (builtin.target.os.tag) {
        .windows => b.pathJoin(&.{ root, "lib", "x64" }),
        else => b.pathJoin(&.{ root, "lib64" }),
    };
}

fn cudaLibSearchPath(b: *std.Build) ?[]const u8 {
    if (b.graph.environ_map.get("CUDA_PATH")) |root| {
        return cudaLibDirForRoot(b, root);
    }
    if (b.graph.environ_map.get("CUDA_HOME")) |root| {
        return cudaLibDirForRoot(b, root);
    }
    // Derive toolkit root from the nvcc we would actually invoke.
    if (findNvcc(b)) |nvcc| {
        const bin_dir = std.Io.Dir.path.dirname(nvcc) orelse return null;
        const root = std.Io.Dir.path.dirname(bin_dir) orelse return null;
        return cudaLibDirForRoot(b, root);
    }
    return null;
}

fn nvccAvailable(b: *std.Build) bool {
    return findNvcc(b) != null;
}

/// `true` when the user wants the backend: default on if eligible, `-D*=false` opts out.
fn gpuBackendWanted(opt: ?bool, eligible: bool) bool {
    return (opt orelse true) and eligible;
}

fn warnGpuFlagIfIgnored(
    target: std.Build.ResolvedTarget,
    opt: ?bool,
    eligible: bool,
    comptime flag: []const u8,
) void {
    if (opt != true or eligible) return;
    std.debug.print(
        "\nWARNING: -D{s}=true ignored for {s}-{s}-{s}; {s} is only linked for native Windows and Linux gnu.\n" ++
            "Building without that GPU backend.\n\n",
        .{
            flag,
            @tagName(target.result.cpu.arch),
            @tagName(target.result.os.tag),
            @tagName(target.result.abi),
            flag,
        },
    );
}

fn reportMissingNvcc(enable_opencl: bool) void {
    if (enable_opencl) {
        std.debug.print(
            "\nWARNING: CUDA requested but `nvcc` was not found.\n" ++
                "Building with OpenCL only (install the CUDA toolkit for a CUDA+OpenCL dual binary).\n" ++
                "Install the CUDA toolkit / set CUDA_PATH, or pass -Dcuda=false to silence this.\n\n",
            .{},
        );
    } else {
        std.debug.print(
            "\nWARNING: CUDA requested (-Dcuda=true / default) but `nvcc` was not found.\n" ++
                "Building with the CPU-only GPU stub — GPU-accelerated hashes will be disabled.\n" ++
                "Install the CUDA toolkit / set CUDA_PATH, or pass -Dcuda=false to silence this.\n\n",
            .{},
        );
    }
}

/// CUDA/OpenCL artefacts match the host toolkit. Only native Windows and
/// Linux gnu may link them; musl, macOS, cross-arch, and cross-OS builds use
/// the CPU stub (host nvcc emits host-format objects a cross-OS link rejects).
fn targetSupportsGpuBackend(target: std.Build.ResolvedTarget) bool {
    const t = target.result;
    if (t.cpu.arch != builtin.target.cpu.arch) return false;
    if (t.os.tag != builtin.target.os.tag) return false;
    return switch (t.os.tag) {
        .windows => true,
        .linux => t.abi.isGnu(),
        else => false,
    };
}

fn addGpuLib(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    enable_cuda: bool,
    enable_opencl: bool,
) *std.Build.Step.Compile {
    const lib = b.addLibrary(.{
        .name = "hc-gpu",
        .linkage = .static,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    lib.root_module.addIncludePath(b.path("src/abi"));

    if (enable_cuda) {
        // nvcc is guaranteed present (guarded by nvccAvailable at the call site).
        const nvcc = findNvcc(b) orelse @panic("nvcc not found despite enable_cuda");
        // abi/: canonical gpu_abi.h + gpu_hashes.h / gpu_prefix.h.
        const inc_abi = b.root.joinString(b.allocator, "src/abi") catch @panic("OOM");
        // Dual build: rename CUDA ABI to cuda_* so OpenCL can keep ocl_* and
        // gpu_dispatch.c owns the public unprefixed symbols.
        const dual = enable_opencl;
        const gpu_prefix = b.root.joinString(b.allocator, "src/abi/gpu_prefix.h") catch @panic("OOM");

        // Zig's Run-step cache hashes argv path strings + addFileArg inputs, not
        // the nvcc binary itself. Without a version stamp, an in-place toolkit
        // upgrade keeps stale host/device .o objects. Header-only ABI changes
        // (e.g. gpu_abi.h field removal) were similarly invisible — CI then
        // linked Zig with a new layout against cached .o that still offset
        // stream_ by the old field, and every kernel died with
        // cudaErrorInvalidValue. Linux uses -MMD depfiles; Windows (no -MMD)
        // plus both platforms list gpu_abi.h via addFileInput. This stamp
        // covers toolkit swaps at the same install path.
        const nvcc_version = switch (b.runFallible(&.{ nvcc, "--version" }, .{ .stderr_behavior = .ignore })) {
            .success => |stdout| stdout,
            .spawn_failed, .bad_exit_code, .crashed => "unknown",
        };
        const nvcc_stamp = b.addWriteFiles().add("nvcc-version.txt", nvcc_version);

        // Per-file nvcc compilation → host+device objects (cached individually).
        const is_windows = target.result.os.tag == .windows;
        const obj_ext = if (is_windows) "obj" else "o";
        const cu_bases = [_][]const u8{
            "blake2b", "blake2s", "blake3", "crc32",  "gpu",    "md2",  "md4",    "md5",    "rmd128", "rmd160",
            "rmd256",  "rmd320",  "sha1",   "sha224", "sha256", "sha3", "sha384", "sha512", "tiger",  "whirlpool",
        };
        for (cu_bases) |base| {
            const step = b.addSystemCommand(&.{nvcc});
            step.setName(b.fmt("nvcc {s}", .{base}));
            // Linux: -MMD/-MF so Zig records transitive includes (gpu_abi.h, …).
            // Windows nvcc+MSVC rejects these flags (exit 1, no useful stderr in
            // the Zig Run step); rely on explicit addFileInput below instead.
            // Pass -MF as its own argv entry: nvcc rejects the glued -MFpath
            // form that addDepFileOutputArg2 with a `.prefix` would emit.
            if (!is_windows) {
                step.addArgs(&.{ "-MMD", "-MF" });
                _ = step.addDepFileOutputArg2("deps.d", .{});
            }
            step.addArgs(&.{ "-c", "-arch=sm_75", "-std=c++17", "-O2" });
            if (!is_windows) step.addArgs(&.{ "--compiler-options", "-fPIC" });
            if (dual) step.addArgs(&.{ "-DHC_GPU_NS_CUDA", "-include", gpu_prefix });
            step.addArgs(&.{ "-I", inc_abi, "-o" });
            step.setCwd(b.path("."));
            const obj = step.addOutputFileArg2(b.fmt("{s}.{s}", .{ base, obj_ext }), .{});
            step.addFileArg2(b.path(b.fmt("src/cuda/{s}.cu", .{base})), .{});
            step.addFileInput(nvcc_stamp);
            // Always list ABI headers: required on Windows (no -MMD) and a
            // belt-and-suspenders check on Linux. Layout drift here breaks
            // every kernel launch with cudaErrorInvalidValue.
            step.addFileInput(b.path("src/abi/gpu_abi.h"));
            step.addFileInput(b.path("src/abi/gpu_hashes.h"));
            if (dual) step.addFileInput(b.path("src/abi/gpu_prefix.h"));
            lib.root_module.addObjectFile(obj);
        }
    }

    if (enable_opencl) {
        // Dual (CUDA+OpenCL): compile OpenCL as ocl_*; gpu_dispatch.c owns the
        // public gpu_* ABI. OpenCL-only mirrors CUDA-only — export gpu_* directly.
        // Absolute -include path: relative -include triggers Zig CacheCheckFailed.
        const gpu_prefix = b.root.joinString(b.allocator, "src/abi/gpu_prefix.h") catch @panic("OOM");
        // c23: #embed of kernels/*.cl in ocl_algos.c.
        const ocl_flags: []const []const u8 = if (enable_cuda)
            &.{ "-std=c23", "-DHC_GPU_NS_OCL", "-include", gpu_prefix }
        else
            &.{"-std=c23"};
        lib.root_module.addIncludePath(b.path("src/opencl"));
        if (target.result.os.tag != .windows) {
            lib.root_module.linkSystemLibrary("dl", .{});
        }
        lib.root_module.addCSourceFiles(.{
            .files = &.{
                "src/opencl/ocl_dyn.c",
                "src/opencl/ocl_gpu.c",
                "src/opencl/ocl_common.c",
                "src/opencl/ocl_algos.c",
            },
            .flags = ocl_flags,
        });
        if (enable_cuda) {
            lib.root_module.addCSourceFile(.{
                .file = b.path("src/hc/gpu_dispatch.c"),
                .flags = &.{"-std=c11"},
            });
        }
    }

    if (!enable_cuda and !enable_opencl) {
        lib.root_module.addCSourceFile(.{
            .file = b.path("src/hc/gpu_stub.c"),
            .flags = &.{},
        });
    }
    return lib;
}

fn attachCudaArchive(b: *std.Build, mod: *std.Build.Module) void {
    // The kernel archive is linked into gpu_lib by addGpuLib; here we only pull
    // in the CUDA runtime + the host-code support libs nvcc objects reference.
    if (cudaLibSearchPath(b)) |lib_dir| {
        mod.addLibraryPath(b.graph.cwdRelativePath(lib_dir));
    }
    // Static CUDA runtime: libcudart_static.a (driver is dlopen'd at runtime,
    // so no libcuda link needed).
    mod.linkSystemLibrary("cudart_static", .{ .preferred_link_mode = .static });

    // Linux nvcc host objects pull in these; Windows uses the MSVC/MinGW runtime.
    // Decide by the target OS, not the host: this archive must not leak host
    // runtime libs into a cross-OS link.
    const os = if (mod.resolved_target) |t| t.result.os.tag else builtin.target.os.tag;
    if (os == .linux) {
        mod.linkSystemLibrary("dl", .{});
        mod.linkSystemLibrary("pthread", .{});
        mod.linkSystemLibrary("rt", .{});
    }
    // nvcc host code references the C++ ABI (__cxa_guard_*, _Unwind_Resume, …).
    // Skip on MSVC Windows where the C++ runtime is linked differently.
    const abi = if (mod.resolved_target) |t| t.result.abi else builtin.target.abi;
    if (abi != .msvc) {
        mod.linkSystemLibrary("stdc++", .{});
    }
}

fn attachOpenclRuntime(mod: *std.Build.Module) void {
    // ICD is loaded at runtime (dlopen / LoadLibrary). libdl only on ELF.
    const os = if (mod.resolved_target) |t| t.result.os.tag else builtin.target.os.tag;
    if (os != .windows) {
        mod.linkSystemLibrary("dl", .{});
    }
}

/// Builds the `hc` executable plus its run/test steps using the shared module
/// graph assembled earlier in `build()`.
fn buildHc(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    strip: bool,
    crypto_lib: *std.Build.Step.Compile,
    bf_lib: *std.Build.Step.Compile,
    gpu_lib: *std.Build.Step.Compile,
    lib_mod: *std.Build.Module,
    hashes_mod: *std.Build.Module,
    modes_mod: *std.Build.Module,
    bf_mod: *std.Build.Module,
    gpu_mod: *std.Build.Module,
    yazap: *std.Build.Dependency,
    build_options_mod: *std.Build.Module,
    test_step: *std.Build.Step,
    enable_cuda: bool,
    enable_opencl: bool,
) void {
    // hc executable: Zig CLI entry point.
    const hc_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    hc_mod.linkLibrary(crypto_lib);
    hc_mod.linkLibrary(bf_lib);
    hc_mod.linkLibrary(gpu_lib);
    hc_mod.addImport("lib", lib_mod);
    hc_mod.addImport("hashes", hashes_mod);
    hc_mod.addImport("modes", modes_mod);
    hc_mod.addImport("bf", bf_mod);
    hc_mod.addImport("gpu", gpu_mod);
    hc_mod.addImport("yazap", yazap.module("yazap"));
    hc_mod.addImport("build_options", build_options_mod);
    linkUnixLibs(hc_mod, target);
    if (enable_cuda) attachCudaArchive(b, hc_mod);
    if (enable_opencl) attachOpenclRuntime(hc_mod);

    const hc = b.addExecutable(.{
        .name = "hc",
        .root_module = hc_mod,
    });
    b.installArtifact(hc);

    const hc_tests = b.addTest(.{ .root_module = hc_mod });
    const run_hc_tests = b.addRunArtifact(hc_tests);
    test_step.dependOn(&run_hc_tests.step);
}

/// Wires the l2h (linq2hash) query frontend: runs flex/bison to generate the
/// parser, compiles the generated C into a static lib, exposes the token table
/// and types to Zig through translate-c, and builds the `l2h` executable.
/// Mirrors the grok build pattern (b.addSystemCommand + addLibrary + translate-c).
fn buildL2h(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    lib_mod: *std.Build.Module,
    hashes_mod: *std.Build.Module,
    modes_mod: *std.Build.Module,
    hash_catalog_mod: *std.Build.Module,
    types_mod: *std.Build.Module,
    yazap: *std.Build.Dependency,
    build_options_mod: *std.Build.Module,
    test_step: *std.Build.Step,
    enable_cuda: bool,
) void {
    const c_code_path = "src/l2h/grammar";
    // b.fmt is the idiomatic 0.16 helper for build-time strings: it returns an
    // arena-duplicated slice and cannot fail, so flex/bison argv are never the
    // empty string that the previous `allocPrint(...) catch ""` produced on OOM.
    const generated_path = b.fmt("{s}/generated", .{c_code_path});
    b.root.createDirPath(b.graph.io, generated_path) catch {};

    const flex_input = b.fmt("{s}/l2h.lex", .{c_code_path});
    const flex_src = b.fmt("{s}/l2h.flex.c", .{generated_path});
    const flex_hdr = b.fmt("{s}/l2h.flex.h", .{generated_path});
    const flex_opt = b.fmt("--outfile={s}", .{flex_src});
    const flex_hdr_opt = b.fmt("--header-file={s}", .{flex_hdr});

    const bison_input = b.fmt("{s}/l2h.y", .{c_code_path});
    const bison_src = b.fmt("{s}/l2h.tab.c", .{generated_path});
    const bison_opt = b.fmt("--output={s}", .{bison_src});

    const c_sources = [_][]const u8{
        flex_src,
        bison_src,
    };

    var flex_args: []const []const u8 = undefined;
    var bison_args: []const []const u8 = undefined;

    switch (builtin.target.os.tag) {
        .linux => {
            // Flex 2.6.10 emits invalid C with --fast for the anchored comment rule.
            flex_args = &[_][]const u8{ "flex", flex_opt, flex_hdr_opt, flex_input };
            bison_args = &[_][]const u8{ "bison", bison_opt, "-dy", "-Wno-yacc", "-Wno-other", bison_input };
        },
        .windows => {
            flex_args = &[_][]const u8{ "flex", "--fast", "--wincompat", flex_opt, flex_hdr_opt, flex_input };
            bison_args = &[_][]const u8{ "bison", bison_opt, "-dy", "-Wno-yacc", "-Wno-other", bison_input };
        },
        .macos => {
            flex_args = &[_][]const u8{ "/usr/local/opt/flex/bin/flex", "--fast", flex_opt, flex_hdr_opt, flex_input };
            bison_args = &[_][]const u8{ "/usr/local/opt/bison/bin/bison", bison_opt, "-dy", "-Wno-yacc", "-Wno-other", bison_input };
        },
        else => @compileError("Unsupported OS for l2h: " ++ @tagName(builtin.target.os.tag)),
    }

    const flex = b.addSystemCommand(flex_args);
    const bison = b.addSystemCommand(bison_args);
    bison.step.dependOn(&flex.step);

    const l2h_c_lib = b.addLibrary(.{
        .name = "l2h-c",
        .linkage = .static,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });

    l2h_c_lib.root_module.addIncludePath(b.path(c_code_path));
    l2h_c_lib.root_module.addIncludePath(b.path(generated_path));
    l2h_c_lib.root_module.addIncludePath(b.path("src/srclib"));
    // clang under the MSVC target is stricter than gcc on the generated
    // bison/flex C: it errors on bison's const-discard (l2h.tab.c). The flex
    // `read` name is remapped to `_read` in l2h.lex for windows; keep the
    // deprecated-declarations silence for any remaining CRT aliases.
    const l2h_c_flags: []const []const u8 = if (target.result.os.tag == .windows)
        &.{ "-Wno-incompatible-pointer-types-discards-qualifiers", "-Wno-deprecated-declarations" }
    else
        &.{};
    l2h_c_lib.root_module.addCSourceFiles(.{ .files = &c_sources, .flags = l2h_c_flags });
    l2h_c_lib.step.dependOn(&bison.step);

    // Surface tokens/YYSTYPE/callback externs to Zig.
    const translate_c_dep = b.dependency("translate_c", .{});
    const translate_c = translateC(translate_c_dep, "l2h_c", b.path("src/l2h/c.h"), target, optimize);
    translate_c.addIncludePath(b.path(c_code_path));
    translate_c.addIncludePath(b.path(generated_path));
    translate_c.addIncludePath(b.path("src/srclib"));
    translate_c.run.step.dependOn(&bison.step);

    // PCRE2: MATCH ("~") / NOT MATCH ("!~"). Override gnu's default shared
    // linkage so both gnu and musl get a static archive.
    const pcre2_dep = b.dependency("pcre2", .{
        .target = target,
        .optimize = optimize,
        .linkage = .static,
    });
    const translate_pcre = translateC(translate_c_dep, "pcre2", pcre2_dep.namedLazyPath("pcre2.h"), target, optimize);
    translate_pcre.defineCMacro("PCRE2_CODE_UNIT_WIDTH", "8");
    translate_pcre.defineCMacro("PCRE2_STATIC", "");
    translate_pcre.run.step.dependOn(&pcre2_dep.artifact("pcre2-8").step);

    const fehler_dep = b.dependency("fehler", .{});
    const c_mod = translate_c.mod;
    const re_mod = translate_pcre.mod;
    const pcre2_lib = pcre2_dep.artifact("pcre2-8");
    const fehler_mod = fehler_dep.module("fehler");
    const yazap_mod = yazap.module("yazap");

    const strip = optimize != .debug;
    // l2h executable: parser driver (main.zig) + frontend/backend/processor.
    const l2h_mod = b.createModule(.{
        .root_source_file = b.path("src/l2h/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
    });
    wireL2hModule(l2h_mod, l2h_c_lib, c_mod, re_mod, pcre2_lib, lib_mod, hashes_mod, modes_mod, build_options_mod, fehler_mod, yazap_mod, enable_cuda, b);

    const l2h = b.addExecutable(.{
        .name = "l2h",
        .root_module = l2h_mod,
    });
    b.installArtifact(l2h);

    // Unit tests for the Zig-side frontend/backend/processor semantics.
    const l2h_tests = b.addTest(.{ .root_module = l2h_mod });
    const run_l2h_tests = b.addRunArtifact(l2h_tests);
    test_step.dependOn(&run_l2h_tests.step);

    // Fuzz l2h via `-q`: hybrid stubs — `fuzz_stub/hashes` computes string
    // digests with Zig std (no OpenSSL); `fuzz_stub/modes` no-ops file/dir
    // walks and hash-restore. Full production crypto + `-fno-strip` SEGVs
    // Zig 0.16, so this keeps ReleaseSafe + DWARF for `--fuzz`.
    // The stubs import C-free `hash_catalog` / `types`. The fuzz root
    // is unstripped, and importing the stripped production instances of
    // those modules from it SEGVs the Zig 0.16 compiler, so the fuzz build
    // gets unstripped copies.
    const fuzz_catalog_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/hash_catalog.zig"),
        .target = target,
        .optimize = optimize,
        .strip = false,
    });
    const fuzz_types_mod = b.createModule(.{
        .root_source_file = b.path("src/hc/types.zig"),
        .target = target,
        .optimize = optimize,
        .strip = false,
    });
    fuzz_types_mod.addImport("lib", lib_mod);
    fuzz_types_mod.addImport("hash_catalog", fuzz_catalog_mod);
    const fuzz_stubs = fuzzStubModules(b, target, optimize, false, lib_mod, fuzz_catalog_mod, fuzz_types_mod);

    // The stubs must expose what production exposes. Checked in the normal
    // test build, which can link the C code the fuzz build cannot; these
    // stubs share the production types so signatures compare equal. Every
    // module here strips like production, for the same compiler SEGV.
    const parity_stubs = fuzzStubModules(b, target, optimize, strip, lib_mod, hash_catalog_mod, types_mod);
    const stub_parity_mod = b.createModule(.{
        .root_source_file = b.path("src/l2h/fuzz_stub/parity_test.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
    });
    stub_parity_mod.addImport("modes", modes_mod);
    stub_parity_mod.addImport("hashes", hashes_mod);
    stub_parity_mod.addImport("stub_modes", parity_stubs.modes);
    stub_parity_mod.addImport("stub_hashes", parity_stubs.hashes);
    const stub_parity_tests = b.addTest(.{ .name = "fuzz_stub_parity", .root_module = stub_parity_mod });
    test_step.dependOn(&b.addRunArtifact(stub_parity_tests).step);

    const l2h_fuzz_mod = b.createModule(.{
        .root_source_file = b.path("src/l2h/fuzz.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = false,
    });
    wireL2hModule(l2h_fuzz_mod, l2h_c_lib, c_mod, re_mod, pcre2_lib, lib_mod, fuzz_stubs.hashes, fuzz_stubs.modes, build_options_mod, fehler_mod, yazap_mod, false, b);

    const l2h_fuzz = b.addTest(.{
        .name = "l2h_fuzz",
        .root_module = l2h_fuzz_mod,
        .filters = &.{"fuzz query"},
    });
    const run_l2h_fuzz = b.addRunArtifact(l2h_fuzz);
    const fuzzing_step = b.step("fuzzing", "Fuzz l2h queries (-q; std string hashes, stub file/dir/restore)");
    fuzzing_step.dependOn(&run_l2h_fuzz.step);
    test_step.dependOn(&run_l2h_fuzz.step);
}

const FuzzStubs = struct {
    hashes: *std.Build.Module,
    modes: *std.Build.Module,
};

/// `fuzz_stub/hashes` + `fuzz_stub/modes` on top of the given C-free
/// catalog and modes types.
fn fuzzStubModules(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    strip: bool,
    lib_mod: *std.Build.Module,
    catalog_mod: *std.Build.Module,
    types_mod: *std.Build.Module,
) FuzzStubs {
    const hashes = b.createModule(.{
        .root_source_file = b.path("src/l2h/fuzz_stub/hashes.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
    hashes.addImport("hash_catalog", catalog_mod);
    const modes = b.createModule(.{
        .root_source_file = b.path("src/l2h/fuzz_stub/modes.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
    });
    modes.addImport("hashes", hashes);
    modes.addImport("types", types_mod);
    modes.addImport("lib", lib_mod);
    return .{ .hashes = hashes, .modes = modes };
}

fn wireL2hModule(
    mod: *std.Build.Module,
    l2h_c_lib: *std.Build.Step.Compile,
    c_mod: *std.Build.Module,
    re_mod: *std.Build.Module,
    pcre2_lib: *std.Build.Step.Compile,
    lib_mod: *std.Build.Module,
    hashes_mod: *std.Build.Module,
    modes_mod: *std.Build.Module,
    build_options_mod: *std.Build.Module,
    fehler_mod: *std.Build.Module,
    yazap_mod: *std.Build.Module,
    enable_cuda: bool,
    b: *std.Build,
) void {
    mod.linkLibrary(l2h_c_lib);
    mod.addImport("c", c_mod);
    mod.addImport("re", re_mod);
    mod.linkLibrary(pcre2_lib);
    mod.addImport("lib", lib_mod);
    mod.addImport("hashes", hashes_mod);
    mod.addImport("modes", modes_mod);
    mod.addImport("build_options", build_options_mod);
    mod.addImport("fehler", fehler_mod);
    mod.addImport("yazap", yazap_mod);
    if (enable_cuda) attachCudaArchive(b, mod);
}

/// Translates a C header with the translate-c package. Struct fields get
/// default initializers, as the deprecated b.addTranslateC did: Zig code
/// zero-initializes C structs with `.{}`.
fn translateC(
    dep: *std.Build.Dependency,
    name: []const u8,
    c_source_file: std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
) Translator {
    return .init(dep, .{
        .name = name,
        .c_source_file = c_source_file,
        .target = target,
        .optimize = optimize,
        .default_init = true,
    });
}
