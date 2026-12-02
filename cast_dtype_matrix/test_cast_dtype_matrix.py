"""cast op dtype support matrix: every (src dtype, dst dtype) pair over ALL_SCALAR_DTYPES.

Kernel:   y = x.to(DST)            # triton.language.cast
Buffers:  raw byte tensors on device, pointers bitcast in-kernel, so the case only
          depends on cast support and not on torch_npu dtype support.
Reference: torch CPU ``x.to(dst)``.

Each case appends one JSON line to ``$CAST_MATRIX_OUT/<case id>.json``.
"""

import importlib.util
import json
import os
import signal
import time
import traceback

import pytest
import torch
import torch_npu
import triton
import triton.language as tl

CASE_TIMEOUT_S = int(os.environ.get("CAST_CASE_TIMEOUT", "180"))
N = 256

TOKEN_TL = {
    "uint8": tl.uint8,
    "int8": tl.int8,
    "uint16": tl.uint16,
    "int16": tl.int16,
    "uint32": tl.uint32,
    "int32": tl.int32,
    "uint64": tl.uint64,
    "int64": tl.int64,
    "fp16": tl.float16,
    "fp32": tl.float32,
    "fp64": tl.float64,
    "bf16": tl.bfloat16,
    "fp8e4m3": tl.float8e4nv,
    "fp8e5m2": tl.float8e5,
    "bool": tl.int1,
}
TOKEN_TORCH = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "uint16": torch.uint16,
    "int16": torch.int16,
    "uint32": torch.uint32,
    "int32": torch.int32,
    "uint64": torch.uint64,
    "int64": torch.int64,
    "fp16": torch.float16,
    "fp32": torch.float32,
    "fp64": torch.float64,
    "bf16": torch.bfloat16,
    "fp8e4m3": torch.float8_e4m3fn,
    "fp8e5m2": torch.float8_e5m2,
    "bool": torch.bool,
}
# Extra concrete runtime spellings of the two fp8 columns (FP8E4_DTYPES / FP8E5_DTYPES).
TOKEN_VARIANTS = {
    "fp8e4m3": ["fp8e4b8", "fp8e4b15"],
    "fp8e5m2": ["fp8e5b16"],
}
# Variant -> torch dtype used for the CPU reference; None = no reference, run-only.
VARIANT_TORCH = {"fp8e4b8": torch.float8_e4m3fn, "fp8e4b15": None, "fp8e5b16": None}

SIGNED = [-7, -3, -1, 0, 1, 5, 42, 120]
UNSIGNED = [0, 1, 3, 7, 42, 120, 200, 255]
FLOATS = [-3.5, -2.25, -1.0, -0.5, 0.0, 0.25, 1.0, 2.5]
BOOLS = [0, 1, 0, 1, 1, 0, 1, 0]
VALUES = {
    "int8": SIGNED, "int16": SIGNED, "int32": SIGNED, "int64": SIGNED,
    "uint8": UNSIGNED, "uint16": UNSIGNED, "uint32": UNSIGNED, "uint64": UNSIGNED,
    "fp16": FLOATS, "fp32": FLOATS, "fp64": FLOATS, "bf16": FLOATS,
    "fp8e4m3": FLOATS, "fp8e5m2": FLOATS,
    "bool": BOOLS,
}


def _load_dtype_config():
    """Prefer the installed runtime config, fall back to the repo source file."""
    try:
        from triton.backends.ascend import op_dtype_config as cfg  # noqa: PLC0415
        return cfg
    except Exception:  # noqa: BLE001
        path = os.environ.get(
            "OP_DTYPE_CONFIG",
            "/home/l00654397/triton-ascend/third_party/ascend/backend/op_dtype_config.py",
        )
        spec = importlib.util.spec_from_file_location("op_dtype_config", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


CFG = _load_dtype_config()
ALL_DTYPES = list(CFG.ALL_SCALAR_DTYPES)


def _cases():
    cases = []
    for s in ALL_DTYPES:
        for d in ALL_DTYPES:
            cases.append(pytest.param(s, d, s, None, id=f"src_{s}_to_{d}"))
            # fp8 variants: only when the *other* side is a stable dtype (fp8<->fp8 kept to base).
            for side in ("src", "dst"):
                for v in TOKEN_VARIANTS.get(s if side == "src" else d, []):
                    if (d if side == "src" else s) in TOKEN_VARIANTS:
                        continue
                    sid = f"{s}V{v}" if side == "src" else s
                    did = f"{d}V{v}" if side == "dst" else d
                    cases.append(pytest.param(s, d, v if side == "src" else None,
                                              v if side == "dst" else None,
                                              id=f"src_{sid}_to_{did}"))
    return cases


def _concrete(token, variant):
    if variant is None:
        return getattr(tl, {"fp8e4m3": "float8e4nv", "fp8e5m2": "float8e5"}.get(token, token))
    return getattr(tl, variant)


def _torch_dtype(token, variant):
    if variant is None:
        return TOKEN_TORCH[token]
    return VARIANT_TORCH[variant]


def _bucket():
    try:
        from triton.backends.ascend import dtype_guard  # noqa: PLC0415
        return dtype_guard.arch_bucket(None)
    except Exception:  # noqa: BLE001
        return "a2a3"


def _doc_supported(bucket):
    return set(CFG.OP_DTYPE_RULES["cast"]["supported"][bucket])


@triton.jit
def cast_kernel(x_ptr, y_ptr, SRC: tl.constexpr, DST: tl.constexpr, NUM: tl.constexpr):
    offs = tl.arange(0, NUM)
    xp = x_ptr.to(tl.pointer_type(SRC), bitcast=True)
    yp = y_ptr.to(tl.pointer_type(DST), bitcast=True)
    x = tl.load(xp + offs)
    y = x.to(DST)
    tl.store(yp + offs, y)


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout(f"case watchdog timeout {CASE_TIMEOUT_S}s")


def _record(case_id, rec):
    out_dir = os.environ.get("CAST_MATRIX_OUT")
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{case_id}.json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1, default=str)


@pytest.mark.parametrize("src,dst,src_variant,dst_variant", _cases())
def test_cast_dtype(src, dst, src_variant, dst_variant, request):
    sid = f"{src}V{src_variant}" if src_variant else src
    did = f"{dst}V{dst_variant}" if dst_variant else dst
    case_id = f"src_{sid}_to_{did}"
    bucket = _bucket()
    doc_ok = src in _doc_supported(bucket) and dst in _doc_supported(bucket)
    src_tl, dst_tl = _concrete(src, src_variant), _concrete(dst, dst_variant)
    src_th = TOKEN_TORCH[src]
    dst_th = _torch_dtype(dst, dst_variant)

    x_cpu = torch.tensor(VALUES[src] * (N // 8), dtype=src_th)
    ref = None
    if dst_th is not None:
        ref = x_cpu.to(dst_th)
    x_dev = x_cpu.view(torch.uint8).to("npu")
    y_bytes = torch.empty(N * (dst_th.element_size() if dst_th is not None else 1), dtype=torch.uint8, device="npu")
    y_bytes.fill_(0)
    rec = {
        "case": case_id, "src": sid, "dst": did,
        "src_tl": str(src_tl).replace("triton.language.", "").replace("tl.", ""),
        "dst_tl": str(dst_tl).replace("triton.language.", "").replace("tl.", ""),
        "bucket": bucket, "doc_expected": "supported" if doc_ok else "unsupported",
        "status": None, "match": None, "mismatch": None, "error_type": None,
        "message": None, "traceback": None, "seconds": None,
    }
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(CASE_TIMEOUT_S)
    t0 = time.perf_counter()
    try:
        cast_kernel[(1,)](x_dev, y_bytes, SRC=src_tl, DST=dst_tl, NUM=N)
        torch.npu.synchronize()
        elapsed = time.perf_counter() - t0
        y_cpu = y_bytes.cpu().view(dst_th or torch.uint8)
        rec.update(status="RUN_OK", seconds=round(elapsed, 2))
        if ref is not None:
            if ref.numel() != y_cpu.numel():
                raise RuntimeError(f"element count mismatch: got {y_cpu.numel()}, want {ref.numel()}")
            eq = torch.eq(y_cpu, ref)
            if bool(eq.all()):
                rec.update(status="PASS", match=True)
            else:
                bad = (~eq).nonzero().flatten().tolist()
                rec.update(status="MISMATCH", match=False,
                           mismatch={"count": len(bad), "first_index": bad[0],
                                     "first_got": str(y_cpu.flatten()[bad[0]].item()),
                                     "first_ref": str(ref.flatten()[bad[0]].item()),
                                     "max_abs_diff": _max_abs_diff(y_cpu, ref)})
    except BaseException as e:  # noqa: BLE001
        rec.update(status="REJECTED" if type(e).__name__ == "UnsupportedDtypeError" else "ERROR",
                   error_type=type(e).__name__, message=_short(e), traceback=traceback.format_exc(),
                   seconds=round(time.perf_counter() - t0, 2))
    finally:
        signal.alarm(0)
    _record(case_id, rec)
    assert rec["status"] in ("PASS", "REJECTED", "RUN_OK"), (
        f"{case_id}: status={rec['status']} doc_expected={rec['doc_expected']} "
        f"{rec.get('mismatch')} {rec.get('message')}")


def _short(e, limit=600):
    text = " ".join(str(e).split())
    return text[:limit] + ("..." if len(text) > limit else "")


def _max_abs_diff(a, b):
    try:
        return float((a.to(torch.float32) - b.to(torch.float32)).abs().max())
    except Exception:  # noqa: BLE001
        return None


def test_zz_env():
    rec = {"torch": torch.__version__, "torch_npu": torch_npu.__version__,
           "triton": triton.__version__, "bucket": _bucket(),
           "device": _device_name(), "op_dtype_config": getattr(CFG, "__file__", "?")}
    _record("_env", rec)


def _device_name():
    try:
        return torch.npu.get_device_name(0)
    except Exception as e:  # noqa: BLE001
        return f"unknown ({type(e).__name__}: {e})"
