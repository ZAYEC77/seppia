#!/usr/bin/env python3
"""Self-tests for scripts/perf_lint.py; no compiler, CUDA toolkit, or GPU required."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import perf_lint  # noqa: E402


def write_case(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_note_shadowing_scans_unmasked_strings() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_note_") as td:
        root = Path(td)
        bad = write_case(
            root,
            "src/models/qwen4/forward.cpp",
            "\n".join(
                [
                    'perf::state().note("decode_graph", "OFF(fallback)");',
                    'perf::state().note("l2_hints", "disabled");',
                    'perf::state().note("moe_mma", "off");',
                    'perf::state().note("decode_graph_error", "cudaErrorStreamCaptureUnsupported");',
                    '// perf::state().note("decode_graph", "comment_ignored");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad, root=root)
        shadow = [f for f in findings if f.rule == "note-shadowing-perf-field"]
        assert [f.line for f in shadow] == [1, 2, 3], f"expected lines [1, 2, 3], got {shadow}"


def test_raw_seppia_perf_log() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_raw_") as td:
        root = Path(td)
        bad_model = write_case(
            root,
            "src/models/qwen4/qwen4.cpp",
            "\n".join(
                [
                    'log::info("[seppia:perf] manual=1");',
                    'log::warn("[seppia:perf:warn] manual");',
                    '// log::info("[seppia:perf] comment_ignored");',
                    'log::info("qwen4: normal_info_ok");',
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(bad_model, root=root)
        raw = [f for f in findings if f.rule == "raw-seppia-perf-log"]
        assert [f.line for f in raw] == [1, 2], f"expected lines [1, 2], got {raw}"

        ok_core = write_case(
            root,
            "src/core/perf.cpp",
            'log::warn("[seppia:perf:warn] " + warns);\n',
        )
        core_raw = [f for f in perf_lint.scan_file(ok_core, root=root) if f.rule == "raw-seppia-perf-log"]
        assert not core_raw, f"core/perf.cpp must be allowed to emit [seppia:perf], got {core_raw}"


def test_comment_and_string_masking_bypasses_fixed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_mask_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/models/qwen4/sample.cpp",
            "\n".join(
                [
                    'log::info("https://example.com"); cudaDeviceSynchronize();',
                    "/* inline comment */ cudaDeviceSynchronize();",
                    "/* multiline",
                    "   cudaDeviceSynchronize();",
                    "*/ cudaDeviceSynchronize();",
                    'log::info("cudaDeviceSynchronize()");',
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "device-sync"]
        assert [f.line for f in hits] == [1, 2, 5], f"expected lines [1, 2, 5], got {hits}"


def test_hot_sync_memcpy_and_memset() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_memcpy_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/models/qwen4/hot.cpp",
            "\n".join(
                [
                    "CUDA_CHECK(cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice));",
                    "CUDA_CHECK(cudaMemset(dst, 0, n));",
                    "CUDA_CHECK(cudaMemcpy2D(dst, dp, src, sp, w, h, cudaMemcpyDeviceToHost));",
                    "CUDA_CHECK(cudaMemset2D(dst, dp, 0, w, h));",
                    "CUDA_CHECK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, stream));",
                    "CUDA_CHECK(cudaMemsetAsync(dst, 0, n, stream));",
                ]
            )
            + "\n",
        )
        hits = [f for f in perf_lint.scan_file(case, root=root) if f.rule == "hot-path-sync-alloc"]
        assert [f.line for f in hits] == [1, 2, 3, 4], f"expected lines [1, 2, 3, 4], got {hits}"


def test_unchecked_cuda_and_null_host_func() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_cuda_err_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/engine/example.cpp",
            "\n".join(
                [
                    "void f(cudaStream_t s, cudaEvent_t ev, cudaGraphExec_t exec, cudaGraph_t g) {",
                    "  cudaEventRecord(ev, s);",
                    "  if (true) cudaStreamWaitEvent(s, ev, 0);",
                    "  (void)cudaGraphLaunch(exec, s);",
                    "  static_cast<void>(cublasLtMatmul(a, b, c));",
                    "  cudaGraphInstantiate(&exec, g, 0);",
                    "  cudaLaunchHostFunc(nullptr, fn, arg);",
                    "  CUDA_CHECK(cudaLaunchHostFunc(0, fn, arg));",
                    "  CUDA_CHECK(",
                    "      cudaEventRecord(ev, s));",
                    "  kernels::blas::check(",
                    "      cublasLtMatmul(a, b, c));",
                    "  const cudaError_t err =",
                    "      cudaGraphInstantiate(&exec, g, 0);",
                    "  if (",
                    "      cudaEventRecord(ev, s) != cudaSuccess) { (void)cudaGetLastError(); }",
                    "  cudaEventDestroy(ev);",
                    "  (void)cudaGetLastError();",
                    "  CUDA_CHECK(cudaLaunchHostFunc(s, fn, arg));",
                    "  return cublasLtMatmul(a, b, c);",
                    "}",
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(case, root=root)
        unchecked = [f for f in findings if f.rule == "unchecked-cuda-error"]
        null_stream = [f for f in findings if f.rule == "default-stream-host-func"]
        assert [f.line for f in unchecked] == [2, 3, 4, 5, 6, 7], f"expected unchecked [2..7], got {unchecked}"
        assert [f.line for f in null_stream] == [7, 8], f"expected null_stream [7, 8], got {null_stream}"


def test_sticky_pin_narrow_io_and_opt_data() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_rules_") as td:
        root = Path(td)
        case = write_case(
            root,
            "src/models/qwen4/checks.cpp",
            "\n".join(
                [
                    "void f(void* dst, std::size_t n) {",
                    "  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return; }",
                    "  if (cudaGetDevice(&dev) != cudaSuccess) return;",
                    "  cudaHostAlloc(&dst, n, 0);",
                    "  auto a = cuda::try_pin(n);",
                    "  auto b = cuda::try_pin(n, 0);",
                    "  cuda::PinnedHost c(n);",
                    "  cuda::PinnedHost d(n, cuda::k_default_pin_headroom_bytes);",
                    '  FILE* fp = std::fopen("x", "wb");',
                    "  std::memcpy(dst, opt->data(), n);",
                    "  if (guarded) std::memcpy(dst, guarded->data(), n);",
                    "}",
                ]
            )
            + "\n",
        )
        findings = perf_lint.scan_file(case, root=root)
        by_rule: dict[str, list[int]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append(f.line)
        assert by_rule.get("sticky-cuda-error") == [3], f"sticky-cuda-error: {by_rule}"
        assert by_rule.get("raw-host-pin") == [4], f"raw-host-pin: {by_rule}"
        assert by_rule.get("zero-headroom-pin") == [6, 7], f"zero-headroom-pin: {by_rule}"
        assert by_rule.get("win32-narrow-fopen-or-rename") == [9], f"win32-narrow: {by_rule}"
        assert by_rule.get("unguarded-optional-data") == [10], f"unguarded-optional-data: {by_rule}"


def test_family_kernel_dir() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_family_k_") as td:
        root = Path(td)
        ok_cases = (
            "src/models/common/dflash2_kernels.cu",
            "src/models/common/vision_kernels.cuh",
            "src/models/qwen4/kernels/ops.cu",
            "src/models/qwen4/kernels/vision/vision.cu",
        )
        for rel in ok_cases:
            p = write_case(root, rel, "__global__ void k() {}\n")
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "family-kernel-dir"]
            assert not hits, f"{rel} should pass family-kernel-dir, got {hits}"

        bad_cases = (
            "src/models/qwen4/kernels.cu",
            "src/models/qwen4/sub/foo.cu",
            "src/models/deepseek/helper.cuh",
        )
        for rel in bad_cases:
            p = write_case(root, rel, "__global__ void k() {}\n")
            hits = [f for f in perf_lint.scan_file(p, root=root) if f.rule == "family-kernel-dir"]
            assert len(hits) == 1, f"{rel} must fail family-kernel-dir, got {hits}"


def test_engine_loop_and_is_kernel_coverage() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_loop_") as td:
        root = Path(td)
        loop_body = "void f(cudaStream_t s, std::size_t n) {\n  cudaStreamSynchronize(s);\n  cuda::PinnedHost p(n);\n}\n"
        for rel in ("src/engine/loop_decode.cpp", "src/engine/loop_tier.cpp", "src/engine/loop/decode.cpp"):
            p = write_case(root, rel, loop_body)
            rules = {f.rule for f in perf_lint.scan_file(p, root=root)}
            assert "hot-path-sync-alloc" in rules, f"{rel} must hit HOT_DIRS, got {rules}"
            assert "unbounded-pin" in rules, f"{rel} must hit PIN_DIRS, got {rules}"

        loopback = write_case(root, "src/engine/loopback.cpp", loop_body)
        lb_rules = {f.rule for f in perf_lint.scan_file(loopback, root=root)}
        assert "hot-path-sync-alloc" not in lb_rules, f"loopback.cpp must not match loop prefix, got {lb_rules}"
        assert "unbounded-pin" not in lb_rules, f"loopback.cpp must not match PIN_DIRS, got {lb_rules}"

        dflash = write_case(root, "src/models/common/dflash2_kernels.cu", "__device__ int g_mailbox[64];\n")
        dflash_rules = {f.rule for f in perf_lint.scan_file(dflash, root=root)}
        assert "static-device-mailbox" in dflash_rules, f"dflash2_kernels.cu must hit is_kernel, got {dflash_rules}"

        nested = write_case(
            root,
            "src/kernels/attn/gqa/decode.cu",
            (
                '#include "nn/ctx.h"\n'
                "__device__ int g_box[64];\n"
                "__global__ void bad_k() {}\n"
                "void launch(cudaStream_t s) { launch_pdl(bad_k, 1, 1, 0, true, s); }\n"
            ),
        )
        nested_findings, _ = perf_lint.scan_tree(root)
        nested_rules = {f.rule for f in nested_findings if f.file == "src/kernels/attn/gqa/decode.cu"}
        assert "layer-include-leak" in nested_rules, f"nested kernel must hit layer-include-leak, got {nested_rules}"
        assert "static-device-mailbox" in nested_rules, f"nested kernel must hit static-device-mailbox, got {nested_rules}"
        assert "pdl-missing-wait" in nested_rules, f"nested kernel must hit pdl-missing-wait, got {nested_rules}"


def test_perf_lint_pdl_noncoherent_ldg() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_pdl_ldg_") as td:
        root = Path(td)
        write_case(
            root,
            "src/kernels/moe/bad_pdl.cu",
            "\n".join(
                [
                    "__device__ int bad_helper(const int* p) { return __ldg(p); }",
                    "__device__ int good_helper(const int* p) { return pdl_load_gpu_relaxed_i32(p); }",
                    "__global__ void bad_kernel(const int* wl, const float* wts, const float* wf) {",
                    "  pdl_wait();",
                    "  int a = __ldg(wl);",
                    "  float b = load_ro_f32(wts);",
                    "  int c = bad_helper(wl);",
                    "  float d = ld_ro_weight_f32(wf);",
                    "  (void)(a + b + c + d);",
                    "}",
                    "__global__ void good_kernel(const int* wl, const float* wts, const float* wf) {",
                    "  pdl_wait();",
                    "  int a = pdl_load_gpu_relaxed_i32(wl);",
                    "  float b = pdl_load_gpu_relaxed_f32(wts);",
                    "  int c = good_helper(wl);",
                    "  float d = ld_ro_weight_f32(wf);",
                    "  (void)(a + b + c + d);",
                    "}",
                    "__global__ void non_pdl_kernel(const int* p) { (void)__ldg(p); }",
                    "void run(cudaStream_t s, bool en, const int* wl, const float* wts, const float* wf) {",
                    "  pdl_launch(bad_kernel, dim3(1), dim3(32), 0, s, en, wl, wts, wf);",
                    "  pdl_launch(good_kernel, dim3(1), dim3(32), 0, s, en, wl, wts, wf);",
                    "  pdl_launch(non_pdl_kernel, dim3(1), dim3(32), 0, s, false, wl);",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        pdl_ldg = [f for f in findings if f.rule == "pdl-noncoherent-ldg"]
        assert sorted(f.line for f in pdl_ldg) == [1, 5, 6], f"expected lines [1, 5, 6], got {pdl_ldg}"


def test_cuda_coherence_and_tok_gather_rules() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_cuda_hazards_") as td:
        root = Path(td)
        write_case(
            root,
            "src/kernels/dense/hazards.cu",
            "\n".join(
                [
                    "__global__ void bad_cluster(uint32_t addr, float v) {",
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    '  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");',
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    "}",
                    "__global__ void good_cluster(uint32_t addr, float v) {",
                    '  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");',
                    '  asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");',
                    '  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");',
                    "}",
                    "__global__ void bad_splitk(uint32_t* split_done, uint32_t* done_ctas, int bx) {",
                    "  atomicAdd(split_done + bx, 1u);",
                    "  atomicAdd(done_ctas, 1u);",
                    "}",
                    "__global__ void good_splitk(uint32_t* split_done, int bx) {",
                    "  (void)splitk_arrive_last_u32(split_done, bx, 4);",
                    "}",
                    "__global__ void bad_embed(const int64_t* tokens, const float* table, float* out) {",
                    "  const int64_t tok = tokens[blockIdx.x];",
                    "  const float* row = table + static_cast<std::size_t>(tok) * 64;",
                    "  out[blockIdx.x] = row[threadIdx.x];",
                    "}",
                    "__global__ void good_embed(const int64_t* tokens, const float* table, int vocab, float* out) {",
                    "  const int64_t tok = tokens[blockIdx.x];",
                    "  if (static_cast<uint64_t>(tok) >= static_cast<uint64_t>(vocab)) return;",
                    "  const float* row = table + static_cast<std::size_t>(tok) * 64;",
                    "  out[blockIdx.x] = row[threadIdx.x];",
                    "}",
                    "__global__ void good_seq_pos(const float* embed, int tokens, float* out) {",
                    "  const int tok = static_cast<int>(blockIdx.x);",
                    "  if (tok >= tokens) return;",
                    "  const float* src = embed + static_cast<std::size_t>(tok) * 64;",
                    "  out[tok] = src[threadIdx.x];",
                    "}",
                ]
            )
            + "\n",
        )
        findings, _ = perf_lint.scan_tree(root)
        by_rule: dict[str, list[int]] = {}
        for f in findings:
            by_rule.setdefault(f.rule, []).append(f.line)
        assert by_rule.get("cluster-relaxed-after-dsmem") == [4], f"cluster: {by_rule}"
        assert by_rule.get("splitk-relaxed-done") == [12, 13], f"splitk: {by_rule}"
        assert by_rule.get("unguarded-tok-gather") == [20], f"tok-gather: {by_rule}"


def test_empty_tree_fails_closed() -> None:
    with tempfile.TemporaryDirectory(prefix="perf_lint_empty_") as td:
        findings, counts = perf_lint.scan_tree(Path(td))
        assert findings == []
        assert counts["kernel_files"] == 0


def test_live_repo_clean() -> None:
    findings, counts = perf_lint.scan_tree(perf_lint.ROOT)
    assert not findings, f"live repo has perf_lint findings: {findings}"
    assert all(v > 0 for v in counts.values()), f"expected non-zero category counts, got {counts}"


def main() -> int:
    test_note_shadowing_scans_unmasked_strings()
    test_raw_seppia_perf_log()
    test_comment_and_string_masking_bypasses_fixed()
    test_hot_sync_memcpy_and_memset()
    test_unchecked_cuda_and_null_host_func()
    test_sticky_pin_narrow_io_and_opt_data()
    test_family_kernel_dir()
    test_engine_loop_and_is_kernel_coverage()
    test_perf_lint_pdl_noncoherent_ldg()
    test_cuda_coherence_and_tok_gather_rules()
    test_empty_tree_fails_closed()
    test_live_repo_clean()
    print("PASS test_perf_lint (12/12)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
