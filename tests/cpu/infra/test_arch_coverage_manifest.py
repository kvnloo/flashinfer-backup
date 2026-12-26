# Copyright (c) 2026 by FlashInfer team. Licensed under Apache-2.0.
"""CPU-only regression tests for the architecture coverage ratchet."""

import json
import re
import runpy
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.cpu_only
ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/infra/check_arch_coverage_manifest.py"
audit = SimpleNamespace(**runpy.run_path(str(SCRIPT)))
PROVIDERS = audit.provider_catalog()


def test_provider_catalog_matches_ci_cuda_versions():
    tags = "sm80 sm89 sm90a sm100a sm103a sm107a sm110a sm120f sm121a"
    assert set(tags.split()) == PROVIDERS
    cake = {"cake_grouped_fp8_gemm", "cake_grouped_fp8_fused_silu_quant"}
    for tag in PROVIDERS:
        specs = audit._static_specs(ROOT, tag)
        assert ("blackwell_bf16_bmm" in specs) == (tag in {"sm100a", "sm103a"})
        assert specs & cake == (cake if tag == "sm100a" else set())


def test_baseline_findings():
    [artifact] = audit.audit_artifact_and_cpp_manifests()
    assert artifact.subject == "CUDNN_SDPA"
    [gap] = audit.audit_backend_requirement_decorators()
    assert gap.subject == "bmm_fp8"
    [unrouted] = audit.audit_jit_major_version_closure()
    assert unrouted.key == ("dispatch", audit.GROUP, "110")


@pytest.mark.parametrize("tag", sorted(PROVIDERS))
def test_aot_registration(monkeypatch, tag):
    pytest.importorskip("torch")
    from flashinfer import aot
    from flashinfer.jit import comm
    from flashinfer.moe_ep.shims.sm120 import cake_mxfp4

    def factory(name, *args, **kwargs):
        arg = next((a for a in args if str(a).startswith("sm_") or a == "cake"), None)
        key = audit._factory(name, arg, kwargs.get("enable_rubin"))
        module = SimpleNamespace(name=key)
        return [module] if name.endswith("_modules") else module

    keep = {"gen_all_modules", "gen_attention"}
    for mod in (aot, comm):
        for name in dir(mod):
            if name.startswith("gen_") and name not in keep:
                monkeypatch.setattr(mod, name, partial(factory, name))
    monkeypatch.setattr(aot, "_gen_cake_tinygemm2_aot_specs", lambda caps: [])
    monkeypatch.setattr(cake_mxfp4, "cake_sm120_megamoe_available", lambda: False)
    monkeypatch.setattr(aot, "get_cuda_version", lambda: aot.Version("13.5"))
    cc = audit._cc(tag)
    ctx = SimpleNamespace(
        TARGET_CUDA_ARCHS={(cc // 10, tag.removeprefix(f"sm{cc // 10}"))},
        get_nvcc_flags_list=lambda **kw: ["compute_" + tag[2:]],
    )
    monkeypatch.setattr(aot, "CompilationContext", lambda: ctx)
    caps = {tag: aot.detect_sm_capabilities()}
    detect = audit._read(ROOT / "flashinfer/aot.py")["detect_sm_capabilities"]
    assert audit._capabilities(ROOT, tag, detect) == caps[tag]
    real = aot.gen_all_modules(*[[]] * 6, caps[tag], **audit.OPTIONS)
    assert not {m.name for m in real} - audit._static_specs(ROOT, tag)
    gaps = audit.audit_aot_provider_registration(aot, caps)
    expected = {k for k in audit.KNOWN_GAPS if k[0] == "aot" and k[2] == str(cc)}
    assert {g.key for g in gaps if g.pillar == "aot"} == expected


def test_moe_arch_closure():
    routes = list(audit._moe_routes(ROOT))
    keys = "bf16 w4a16 nvfp4 fp8_per_tensor fp8_block mxfp8_mxfp4 mxfp8 w4a8 humming"
    names = {name for name, *_ in routes if name.startswith("cutlass")}
    assert names == {"cutlass_" + k for k in keys.split()}
    gaps = audit.audit_moe_runner_arch_closure()
    assert {g.key for g in gaps} == {("aot", "cutlass_fused_moe_sm89", "89")}
    native = {n for n, c, _, _ in routes if c == 89}
    assert native == {"cutlass_bf16", "cutlass_fp8_per_tensor"}
    for family, ccs in [("Trtllm", {100, 103, 107}), ("CudnnFrost", {107, 120})]:
        assert {cc for name, cc, _, _ in routes if name.startswith(family)} == ccs


def _edit(monkeypatch, path, old, new, after=""):
    target = (ROOT / "flashinfer" / path).resolve()
    read = Path.read_text
    text = read(target)
    start = text.index(after)
    assert old in text[start:]
    edited = text[:start] + text[start:].replace(old, new, 1)
    monkeypatch.setattr(Path, "read_text", lambda p: edited if p == target else read(p))


FROST, BLOCK, COL = "CudnnFrostBf16", "BatchInvariantFp8Block", "ColonelsFp8Block"
SUPPORT, BF16 = "backends/cudnn_frost/support.py", "backends/cudnn_frost/bf16/moe.py"
BATCH, CATALOG = "batch_invariant/runner.py", "backends/colonels/catalog.py"


@pytest.mark.parametrize(
    "path,old,new,config,arch",
    [
        (SUPPORT, '"sm_107a", "sm_120a"', '"sm_120a",', FROST, "107"),
        (BF16, "class CudnnFrost", "class Missing", FROST, "supported"),
        ("../jit/cudnn_frost.py", '"sm_107a":', '"sm_109a":', FROST, "107"),
        ("api.py", "arch in (120, 121)", "arch == 120", "SM12xFp8", "121"),
        ("runners.py", "((12, 0), (12, 1))", "unknown()", "SM12xFp8", "supported"),
        (BATCH, "(10, 7)", "(10, 8)", "BatchInvariantBf16", "107 108"),
        (BATCH, "(10, 7)", "(10, 8)", BLOCK, ""),
        (CATALOG, "90 and gated", "103 and gated", COL, "90 103"),
        (CATALOG, "elif arch == 90:", "elif arch == 103:", COL, ""),
        (CATALOG, 'dtype == "fp8"', 'dtype == "other"', COL, "supported"),
        ("batch_invariant/spec_mxfp8.py", ", (10, 7)", "", BLOCK, "107"),
        ("batch_invariant/spec_fp8bs.py", ", (10, 7)", "", BLOCK, "107"),
        ("batch_invariant/runner_fp8bs.py", "ARCHS =", "OTHER =", BLOCK, "supported"),
    ],
)
def test_runner_contracts(monkeypatch, path, old, new, config, arch):
    _edit(monkeypatch, "fused_moe/" + path, old, new)
    gaps = audit.audit_moe_runner_arch_closure()
    matches = [g for g in gaps if g.subject == config + "Config"]
    assert {g.arch for g in matches} == set(arch.split())
    if arch == "supported":
        assert "unrecognized runner contract" in matches[0].detail


@pytest.mark.parametrize(
    "path,helper,versions",
    [
        ("fused_moe", "trtllm_gen_fused_moe_build_inputs", "[10, 12]"),
        ("gemm/core", "_trtllm_gen_gemm_nvcc_flags", "[10]"),
    ],
)
@pytest.mark.parametrize("replacement", ["[12]", "unknown()"])
def test_delegated_jit_flags(monkeypatch, path, helper, versions, replacement):
    kw = "supported_major_versions="
    file = f"jit/{path}.py"
    _edit(monkeypatch, file, kw + versions, kw + replacement, "def " + helper)
    keys = ["trtllm_gen_gemm", "trtllm_low_latency_gemm"]
    if path == "fused_moe":
        keys = ["trtllm_gen_fused_moe_sm100"]
    gaps = audit.audit_jit_major_version_closure()
    for key in keys:
        matches = [g for g in gaps if g.subject == key]
        assert {g.arch for g in matches} == {"100", "103", "107"}
        if replacement == "unknown()":
            assert all("unrecognized" in g.detail for g in matches)


AOT = (ROOT / "flashinfer/aot.py").read_text()
CALL = re.search(r"list\(\s+gen_attention\(.*?\)\s+\)", AOT, re.S)[0]
BMM = "../csrc/trtllm_batched_gemm_runner.cu"
FMHA = "../include/flashinfer/trtllm/fmha/fmhaKernels.cuh"
GATE = 'sm_capabilities.get("sm100a_exact", False)'
EXACT = '(10, "0a") in compilation_context.TARGET_CUDA_ARCHS'
PINS = audit._read(ROOT / "flashinfer/artifacts.py")["CheckSumHash"]
SHA = audit._index(PINS)["TRTLLM_GEN_GEMM"].value
CAKE, BF16_BMM = "jit/gemm/cake_blackwell_bf16_bmm.py", "blackwell_bf16_bmm"
FLAG = "compute_107a,code=sm_107a"
SM100 = 'has_sm("compute_100", "12.8")'
FP8 = "CutlassFp8PerTensorConfig"
SM107 = "mm_mxfp8_smallm_sm107"


@pytest.mark.parametrize(
    "path,old,new,key",
    [
        ("aot.py", CALL, "[]", "mla"),
        ("aot.py", CALL, CALL.replace("has_sm100", "False"), "mla"),
        ("artifacts.py", SHA, "", "sha256"),
        ("jit/core.py", FLAG, FLAG.replace("107", "120"), SM107),
        ("jit/core.py", FLAG, "bad", SM107),
        (CAKE, ": sm103a_nvcc_flags", ": sm100a_nvcc_flags", BF16_BMM),
        ("jit/mla.py", "[10, 11], map_sm107_to_100f=True", "{10, 11}", "mla"),
        ("aot.py", EXACT, "False", "blackwell_bf16_bmm"),
        ("aot.py", EXACT, "unknown()", "blackwell_bf16_bmm"),
        ("aot.py", GATE, GATE.replace("100", "103"), "blackwell_bf16_bmm"),
        ("aot.py", GATE, "unknown()", "blackwell_bf16_bmm"),
        ("aot.py", GATE, "False", "blackwell_bf16_bmm"),
        ("aot.py", SM100, SM100.replace("100", "999"), "fp4_quantization_sm100"),
        ("aot.py", SM100, "unknown()", "fp4_quantization_sm100"),
        ("aot.py", "gen_mla_module()", "other()", "mla"),
        ("jit/gemm/mxfp8_smallm_sm107.py", "=sm107a_nvcc_flags", "=unknown()", SM107),
        ("jit/fused_moe.py", "[8, 10, 12]", "[10, 12]", "trtllm_gen_routing"),
        ("fused_moe/runners.py", "= _CUTLASS_FP8_ARCHS", "= (90,)", FP8),
        ("artifacts.py", '"sm_100a":', '"sm_999a":', "x86_64"),
        (BMM, "::Sm103a:", "::Sm999a:", "cubinArch"),
        (BMM, "return smVersion == 103;", "return smVersion == 100;", "cubinArch"),
        (BMM, "return smVersion == 103;", "return unknown();", "cubinArch"),
        (FMHA, "gpuSM == kSM_107", "gpuSM == kSM_999", "gpuSM"),
        (FMHA, "kernelSM == kSM_103", "kernelSM == kSM_100", "gpuSM"),
        (FMHA, "kernelSM == kSM_103", "unknown()", "gpuSM"),
    ],
)
def test_manifest_drift(monkeypatch, path, old, new, key):
    anchors = {GATE: "def _gen_blackwell_bf16_bmm", EXACT: '"sm100a_exact":'}
    if path == "aot.py":
        assert key in audit._static_specs(ROOT, "sm100a")
    _edit(monkeypatch, path, old, new, anchors.get(old, ""))
    if old in (GATE, SM100, EXACT, CALL):
        missing = {key, "fmha_cutlass_sm100a"} if old == CALL else {key}
        assert not missing & audit._static_specs(ROOT, "sm100a")
        return
    check = audit.audit_artifact_and_cpp_manifests
    if path == "aot.py":
        check = partial(audit.audit_aot_provider_registration, None, PROVIDERS)
    elif path.startswith("jit/"):
        check = audit.audit_jit_major_version_closure
    elif key == FP8:
        check = audit.audit_moe_runner_arch_closure
    unexpected, _ = audit.evaluate_ratchet(check())
    gap = next(g for g in unexpected if g.subject == key)
    if key in (SM107, BF16_BMM) or path == "jit/mla.py":
        assert gap.arch == ("103" if key == BF16_BMM else "107")
    if key == SM107 and new in ("=unknown()", "bad"):
        assert "unrecognized" in gap.detail


def test_ratchet_and_standalone_cli(tmp_path):
    # Isolated, without site-packages. CUDA initialization cannot be required.
    cmd = [sys.executable, "-I", "-S", SCRIPT, "--check", "--json"]
    report = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    assert not report["unexpected"] and not report["stale"]
    gaps = [audit.Finding(**g) for g in report["findings"]]
    for key in audit.KNOWN_GAPS:
        ledger = {k: v for k, v in audit.KNOWN_GAPS.items() if k != key}
        unexpected, stale = audit.evaluate_ratchet(gaps, ledger)
        assert [f.key for f in unexpected] == [key] and not stale
    assert audit.evaluate_ratchet(gaps[1:]) == ([], [gaps[0].key])
