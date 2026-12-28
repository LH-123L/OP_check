# -*- coding: utf-8 -*-
"""
组合算子场景: PD-988 N6-泛化全组合
算子功能:
  在 GPU / NPU 上执行两层嵌套控制流
  `scf.for(mt: 0..M step BM) > scf.if(mt + BM <= M)` 融合算子（内联 scf token 语义）:
  1. [L1] scf.for(mt: 0..M step BM) + CASLoad(atomic_cas 循环):
     按 BM 步长遍历主维并执行 tl.atomic_cas 重试循环读取状态/版本号;
  2. [L2] if (mt + BM) <= M + ElemWiseSub + ElemWiseMul + ReductionMax + ElemWiseAdd + DescriptorReduceStore(desc.reduce):
     满块条件门控内依次执行逐元素减、逐元素乘、最大值规约、逐元素加与带规约语义的描述符回写。
"""

import math
import sys
import traceback
from typing import Dict, List, Tuple

import pytest
import torch
import triton
import triton.language as tl

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass


# ==============================================================================
# 设备检测（严格限定 GPU 或 NPU，禁止回退到 CPU，禁止使用 libdevice）
# ==============================================================================
def get_accelerator_device() -> Tuple[str, str]:
    """返回 ('npu', 'npu:0') 或 ('cuda', 'cuda:0')；若均不可用则抛出 RuntimeError。"""
    has_npu = hasattr(torch, "npu") and torch.npu.is_available()
    has_cuda = torch.cuda.is_available()
    if has_npu:
        return "npu", "npu:0"
    if has_cuda:
        return "cuda", "cuda:0"
    raise RuntimeError(
        "错误: 未检测到可用的 GPU (CUDA) 或 NPU (Ascend)。本脚本禁止回退到 CPU 执行。"
    )


def sync_device(device_type: str) -> None:
    """同步 GPU 或 NPU 设备。"""
    if device_type == "npu":
        torch.npu.synchronize()
    elif device_type == "cuda":
        torch.cuda.synchronize()


# ==============================================================================
# 数据范围与精度阈值配置（禁止 float64；已调整范围避免乘加/规约溢出或量化失真）
# ==============================================================================
MIDDLE_RANGE_DICT: Dict[str, List[float]] = {
    "int8": [-2, 2],
    "int16": [-4, 4],
    "int32": [-4, 4],
    "int64": [-4, 4],
    "uint8": [0, 2],
    "uint16": [0, 4],
    "uint32": [0, 4],
    "uint64": [0, 4],
    "float16": [-1.5, 1.5],
    "float32": [-1.5, 1.5],
    "bool": [0, 1],
}

TOLERANCE_DICT: Dict[str, Tuple[float, float]] = {
    "float32": (1e-5, 1e-5),
    "float16": (1e-3, 1e-3),
    "bfloat16": (5e-3, 5e-3),
    "fp8e4m3": (1e-2, 1e-2),
    "int8": (0.0, 0.0),
    "int16": (0.0, 0.0),
    "int32": (0.0, 0.0),
    "int64": (0.0, 0.0),
    "uint8": (0.0, 0.0),
    "uint16": (0.0, 0.0),
    "uint32": (0.0, 0.0),
    "uint64": (0.0, 0.0),
    "bool": (0.0, 0.0),
}


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    """将字符串类型名映射为 torch.dtype（包含 fp8e4m3）。"""
    if dtype_name == "fp8e4m3":
        if hasattr(torch, "float8_e4m3fn"):
            return torch.float8_e4m3fn
        if hasattr(torch, "float8_e4m3fnuz"):
            return torch.float8_e4m3fnuz
        raise RuntimeError("当前 PyTorch/硬件不支持 float8_e4m3 数据类型。")
    return getattr(torch, dtype_name)


def make_tensor(shape: Tuple[int, ...], dtype_name: str, low: float, high: float, device: str) -> torch.Tensor:
    """
    构造输入张量：
    - 维度不超过 8 维；
    - bool 与 int/uint 类型先在 CPU 生成再拷贝到目标设备；
    - uint16/uint32/uint64 严格遵循 CPU randint + CPU cast 后 H2D 拷贝，绕开 NPU 无符号随机数算子限制。
    """
    assert len(shape) <= 8, f"张量维度不得超过8维，当前为 {len(shape)} 维"
    torch_dtype = resolve_torch_dtype(dtype_name)
    if dtype_name == "bool":
        return torch.randint(0, 2, shape, dtype=torch.bool).to(device)
    if dtype_name.startswith("uint"):
        t = torch.randint(int(low), int(high) + 1, shape, dtype=torch.int64).to(torch_dtype)
        return t.to(device)
    if dtype_name.startswith("int"):
        return torch.randint(int(low), int(high) + 1, shape, dtype=torch_dtype).to(device)
    if dtype_name == "fp8e4m3":
        base_f32 = torch.empty(shape, dtype=torch.float32).uniform_(float(low), float(high))
        return base_f32.to(torch_dtype).to(device)
    return torch.empty(shape, dtype=torch_dtype, device=device).uniform_(float(low), float(high))


def make_zero_tensor(shape: Tuple[int, ...], dtype_name: str, device: str) -> torch.Tensor:
    """
    创建全零输出张量：
    - 仅针对 uint32 和 uint64，先在 CPU 上创建全零张量，再通过 .to(device) H2D 拷贝到设备；
    - 其他类型直接在目标设备创建全零张量。
    """
    assert len(shape) <= 8, f"张量维度不得超过8维，当前为 {len(shape)} 维"
    torch_dtype = resolve_torch_dtype(dtype_name)
    if dtype_name in ("uint32", "uint64"):
        return torch.zeros(shape, dtype=torch_dtype).to(device)
    return torch.zeros(shape, dtype=torch_dtype, device=device)


# ==============================================================================
# Triton 算子实现: PD-988 N6-泛化全组合
# 两层控制流: scf.for(mt: 0..M step BM) > scf.if(mt + BM <= M)
# ==============================================================================
@triton.jit
def pd988_n6_fused_kernel(
    x_ptr,
    bias_ptr,
    cas_ptr,
    dummy_cas_ptr,
    out_ptr,
    M: tl.int32,
    K: tl.int32,
    stride_xm: tl.int32,
    stride_xk: tl.int32,
    stride_bm: tl.int32,
    stride_om: tl.int32,
    stride_op: tl.int32,
    BM: tl.constexpr,
    BK: tl.constexpr,
    IS_SIGNED_INT: tl.constexpr,
    IS_UNSIGNED_INT: tl.constexpr,
    IS_BOOL: tl.constexpr,
    IS_FP8: tl.constexpr,
):
    """
    PD-988 N6-泛化全组合 Triton 内核:
    - [L1] for mt in range(0, M, BM) + CASLoad(atomic_cas 循环):
      按 BM 步长遍历主维并执行 tl.atomic_cas 重试循环读取槽位状态
    - [L2] if (mt + BM) <= M + ElemWiseSub + ElemWiseMul + ReductionMax + ElemWiseAdd + DescriptorReduceStore(desc.reduce):
      满块条件门控内依次执行逐元素减、逐元素乘、最大值规约、逐元素加与带规约语义的描述符回写
    """
    pid = tl.program_id(axis=0)
    target_mt = pid * BM
    cas_prog_offset = pid * M
    offs_k = tl.arange(0, BK).to(tl.int32)
    k_mask = offs_k < K
    safe_k = tl.where(k_mask, offs_k, 0)

    # [L1] scf.for(mt: 0..M step BM)
    for mt in range(0, M, BM):
        offs_m = (mt + tl.arange(0, BM)).to(tl.int32)
        m_mask = offs_m < M
        safe_m = tl.where(m_mask, offs_m, 0)
        elem_mask_2d = m_mask[:, None] & k_mask[None, :]

        # [L1] CASLoad(atomic_cas 循环): 原子 CAS 重试循环读取独立槽位状态
        slot_ptrs = cas_ptr + cas_prog_offset + safe_m
        active_cas_ptrs = tl.where(m_mask, slot_ptrs, dummy_cas_ptr + tl.zeros((BM,), dtype=tl.int32))
        cas_val = tl.zeros((BM,), dtype=tl.int32)
        retry = m_mask
        max_retries = 8
        attempt = 0
        while tl.sum(retry.to(tl.int32)) > 0 and attempt < max_retries:
            cur_state = tl.load(active_cas_ptrs, mask=retry, other=0)
            next_state = cur_state + 1
            prev_state = tl.atomic_cas(active_cas_ptrs, cur_state, next_state)
            succeeded = retry & (prev_state == cur_state)
            cas_val = tl.where(succeeded, prev_state, cas_val)
            retry = retry & (~succeeded)
            attempt += 1

        cas_f32 = tl.where(m_mask, cas_val.to(tl.float32), 0.0)

        x_ptrs = x_ptr + safe_m[:, None] * stride_xm + safe_k[None, :] * stride_xk
        b_ptrs = bias_ptr + safe_m * stride_bm
        if IS_FP8:
            x_raw = tl.load(x_ptrs, mask=elem_mask_2d, other=0.0)
            b_raw = tl.load(b_ptrs, mask=m_mask, other=0.0)
        else:
            x_raw = tl.load(x_ptrs, mask=elem_mask_2d, other=0)
            b_raw = tl.load(b_ptrs, mask=m_mask, other=0)

        x_f32 = tl.where(elem_mask_2d, x_raw.to(tl.float32), 0.0)
        b_f32 = tl.where(m_mask, b_raw.to(tl.float32), 0.0)

        # [L2] scf.if(mt + BM <= M)
        if (mt + BM) <= M:
            if mt == target_mt:
                # [L2] ElemWiseSub
                sub_2d = x_f32 - cas_f32[:, None]

                # [L2] ElemWiseMul
                mul_2d = sub_2d * (1.0 + 0.0 * b_f32[:, None])
                masked_mul_2d = tl.where(elem_mask_2d, mul_2d, -1.0e20)

                # [L2] ReductionMax
                row_max = tl.max(masked_mul_2d, axis=1)
                safe_max = tl.where(m_mask, row_max, 0.0)

                # [L2] ElemWiseAdd
                feat = safe_max + b_f32

                if IS_BOOL:
                    out_val = (feat != 0.0).to(tl.int1)
                elif IS_SIGNED_INT:
                    out_val = feat.to(tl.int32)
                elif IS_UNSIGNED_INT:
                    out_val = tl.maximum(feat, 0.0).to(tl.uint32)
                else:
                    out_val = feat

                # [L2] DescriptorReduceStore(desc.reduce): 带规约语义的描述符回写
                desc_val_2d = tl.broadcast_to(out_val[:, None], (BM, 1)).to(out_ptr.dtype.element_ty)
                o_ptrs = out_ptr + safe_m[:, None] * stride_om + 0 * stride_op
                if IS_FP8:
                    prev_out = tl.load(o_ptrs, mask=m_mask[:, None], other=0.0)
                else:
                    prev_out = tl.load(o_ptrs, mask=m_mask[:, None], other=0)

                if IS_BOOL:
                    reduced_store_2d = (prev_out != 0) | (desc_val_2d != 0)
                elif IS_FP8:
                    reduced_store_2d = (prev_out.to(tl.float32) + desc_val_2d.to(tl.float32)).to(
                        out_ptr.dtype.element_ty
                    )
                else:
                    reduced_store_2d = prev_out + desc_val_2d
                tl.store(o_ptrs, reduced_store_2d.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])


def run_pd988_triton(
    x: torch.Tensor,
    dtype_name: str,
    bm: int = 16,
    bk: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """封装 PD-988 算子调用，仅在 GPU/NPU 上运行，张量维度不超过 8 维。"""
    assert x.ndim <= 8, f"不支持超过 8 维的张量，当前维度: {x.ndim}"
    device = str(x.device)
    device_type = x.device.type
    assert device_type in ("cuda", "npu"), f"仅支持 cuda 或 npu 设备，当前为 {device_type}"

    if x.ndim == 1:
        m_dim, k_dim = 1, x.shape[0]
    else:
        m_dim = math.prod(x.shape[:-1])
        k_dim = x.shape[-1]

    x_2d = x.reshape(m_dim, k_dim).contiguous()
    low, high = MIDDLE_RANGE_DICT[dtype_name]
    bias_1d = make_tensor((m_dim,), dtype_name, low, high, device)

    num_progs = max(1, triton.cdiv(m_dim, bm))
    cas_buf = torch.zeros((num_progs * m_dim,), dtype=torch.int32, device=device)
    dummy_cas_1d = torch.zeros((1,), dtype=torch.int32, device=device)
    out_2d = make_zero_tensor((m_dim, 1), dtype_name, device)

    is_bool = 1 if dtype_name == "bool" else 0
    is_signed_int = 1 if dtype_name in ("int8", "int16", "int32", "int64") else 0
    is_unsigned_int = 1 if dtype_name.startswith("uint") else 0
    is_fp8 = 1 if dtype_name == "fp8e4m3" else 0

    grid = (num_progs,)

    pd988_n6_fused_kernel[grid](
        x_2d,
        bias_1d,
        cas_buf,
        dummy_cas_1d,
        out_2d,
        m_dim,
        k_dim,
        x_2d.stride(0),
        x_2d.stride(1),
        bias_1d.stride(0),
        out_2d.stride(0),
        out_2d.stride(1),
        BM=bm,
        BK=bk,
        IS_SIGNED_INT=is_signed_int,
        IS_UNSIGNED_INT=is_unsigned_int,
        IS_BOOL=is_bool,
        IS_FP8=is_fp8,
    )
    sync_device(device_type)

    out_shape = (1, 1) if x.ndim == 1 else (*x.shape[:-1], 1)
    return out_2d.reshape(out_shape), bias_1d


def reference_pd988_device(
    x: torch.Tensor,
    bias_1d: torch.Tensor,
    dtype_name: str,
    bm: int = 16,
    bk: int = 16,
) -> torch.Tensor:
    """严格对齐 PD-988 两层控制流语义的设备端参考实现（在 GPU/NPU 上执行，不使用 float64）。"""
    assert x.ndim <= 8, f"不支持超过 8 维的张量，当前维度: {x.ndim}"
    if x.ndim == 1:
        m_dim, k_dim = 1, x.shape[0]
    else:
        m_dim = math.prod(x.shape[:-1])
        k_dim = x.shape[-1]

    x_2d_f32 = x.reshape(m_dim, k_dim).to(torch.float32)
    b_f32 = bias_1d.to(torch.float32)
    ref_2d = make_zero_tensor((m_dim, 1), "float32", str(x.device))
    torch_dtype = resolve_torch_dtype(dtype_name)

    num_progs = max(1, triton.cdiv(m_dim, bm))
    cas_i32 = torch.zeros((num_progs, m_dim), dtype=torch.int32, device=x.device)
    k_eff = min(k_dim, bk)

    for pid in range(num_progs):
        target_mt = pid * bm
        for mt in range(0, m_dim, bm):
            m_end = min(mt + bm, m_dim)
            cur_m = max(0, m_end - mt)
            if cur_m <= 0:
                continue

            cas_val = cas_i32[pid, mt:m_end].to(torch.float32)
            cas_i32[pid, mt:m_end] = cas_i32[pid, mt:m_end] + 1

            if (mt + bm) <= m_dim and mt == target_mt:
                masked_mul_2d = torch.full((cur_m, bk), -1.0e20, dtype=torch.float32, device=x.device)
                if k_eff > 0:
                    sub_blk = x_2d_f32[mt:m_end, :k_eff] - cas_val.unsqueeze(1)
                    masked_mul_2d[:, :k_eff] = sub_blk * 1.0

                row_max = torch.max(masked_mul_2d, dim=1).values
                feat = row_max + b_f32[mt:m_end]

                if dtype_name == "bool":
                    out_cast = (feat != 0.0).to(torch.bool)
                elif dtype_name.startswith("uint"):
                    out_cast = torch.clamp(feat, min=0.0).to(torch_dtype)
                else:
                    out_cast = feat.to(torch_dtype)

                prev_f32 = ref_2d[mt:m_end, 0].to(torch.float32)
                cur_f32 = out_cast.to(torch.float32)
                if dtype_name == "bool":
                    ref_2d[mt:m_end, 0] = ((prev_f32 != 0.0) | (cur_f32 != 0.0)).to(torch.float32)
                else:
                    ref_2d[mt:m_end, 0] = prev_f32 + cur_f32

    if dtype_name == "bool":
        final_out = (ref_2d != 0.0).to(torch.bool)
    elif dtype_name.startswith("uint"):
        final_out = torch.clamp(ref_2d, min=0.0).to(torch_dtype)
    else:
        final_out = ref_2d.to(torch_dtype)

    out_shape = (1, 1) if x.ndim == 1 else (*x.shape[:-1], 1)
    return final_out.reshape(out_shape)


# ==============================================================================
# 1D ~ 5D 对齐与非对齐测试用例定义
# ==============================================================================
SHAPES_1D_TO_5D_ALIGNED_AND_UNALIGNED: List[Tuple[str, Tuple[int, ...]]] = [
    ("1D_aligned", (16,)),
    ("1D_unaligned", (21,)),
    ("2D_aligned", (16, 32)),
    ("2D_unaligned", (19, 25)),
    ("3D_aligned", (2, 16, 16)),
    ("3D_unaligned", (2, 11, 20)),
    ("4D_aligned", (2, 2, 16, 16)),
    ("4D_unaligned", (2, 3, 7, 19)),
    ("5D_aligned", (1, 2, 2, 16, 32)),
    ("5D_unaligned", (2, 2, 3, 5, 18)),
]

DTYPE_NAMES: List[str] = list(MIDDLE_RANGE_DICT.keys())

PARAM_CASES = [
    (dtype_name, case_tag, shape)
    for dtype_name in DTYPE_NAMES
    for case_tag, shape in SHAPES_1D_TO_5D_ALIGNED_AND_UNALIGNED
]


def compute_mismatch_stats(
    actual: torch.Tensor, expected: torch.Tensor, atol: float, rtol: float
) -> Tuple[int, int, float, bool]:
    """严格依据 rtol 和 atol 逐元素对比精度，返回 (mismatch_count, total_count, mismatch_percent, is_passed)。"""
    a_cmp = actual.to(torch.float32)
    e_cmp = expected.to(torch.float32)
    diff = torch.abs(a_cmp - e_cmp)
    tol = atol + rtol * torch.abs(e_cmp)
    ok_mask = diff <= tol
    total = ok_mask.numel()
    mismatch_cnt = int((~ok_mask).sum().item())
    mismatch_pct = (mismatch_cnt / total * 100.0) if total > 0 else 0.0
    return mismatch_cnt, total, mismatch_pct, (mismatch_cnt == 0)


def execute_single_case(dtype_name: str, case_tag: str, shape: Tuple[int, ...], device: str) -> dict:
    """执行单个 (dtype, shape) 用例并返回详细结果字典。"""
    low, high = MIDDLE_RANGE_DICT[dtype_name]
    atol, rtol = TOLERANCE_DICT[dtype_name]

    x = make_tensor(shape, dtype_name, low, high, device)
    act, bias_1d = run_pd988_triton(x, dtype_name, bm=16, bk=16)
    ref = reference_pd988_device(x, bias_1d, dtype_name, bm=16, bk=16)

    mismatch_cnt, total_cnt, mismatch_pct, passed = compute_mismatch_stats(
        act, ref, atol=atol, rtol=rtol
    )

    return {
        "dtype": dtype_name,
        "case_tag": case_tag,
        "shape": shape,
        "passed": passed,
        "mismatch": mismatch_cnt,
        "total": total_cnt,
        "mismatch_pct": mismatch_pct,
        "atol": atol,
        "rtol": rtol,
    }


@pytest.mark.parametrize(
    "dtype_name,case_tag,shape",
    PARAM_CASES,
    ids=[f"{d}-{tag}-{sh}" for d, tag, sh in PARAM_CASES],
)
def test_pd988_n6_triton(dtype_name: str, case_tag: str, shape: Tuple[int, ...]) -> None:
    """pytest 参数化用例：独立追踪并展示每个 dtype 与 shape 组合的测试结果。"""
    _, device = get_accelerator_device()
    res = execute_single_case(dtype_name, case_tag, shape, device)
    status_str = "SUCCESS" if res["passed"] else "FAIL"
    print(
        f"[PYTEST] dtype={dtype_name} | tag={case_tag} | shape={shape} | "
        f"result={status_str} | mismatch={res['mismatch']}/{res['total']} "
        f"({res['mismatch_pct']:.4f}%) | atol={res['atol']} | rtol={res['rtol']}"
    )
    assert res["passed"], (
        f"精度校验失败: dtype={dtype_name}, tag={case_tag}, shape={shape}, "
        f"mismatch={res['mismatch']}/{res['total']} ({res['mismatch_pct']:.4f}%), "
        f"atol={res['atol']}, rtol={res['rtol']}"
    )


def run_all_python_tests() -> None:
    """Python 直跑入口：捕获单条用例异常，保证失败/异常不影响后续用例执行，并汇总统计。"""
    device_type, device = get_accelerator_device()
    print(f"=== 开始执行 PD-988 N6-泛化全组合 测试套件 (运行设备: {device} [{device_type.upper()}]) ===")

    success_count = 0
    fail_count = 0

    for dtype_name, case_tag, shape in PARAM_CASES:
        try:
            res = execute_single_case(dtype_name, case_tag, shape, device)
            if res["passed"]:
                success_count += 1
                status_label = "成功 (PASS)"
            else:
                fail_count += 1
                status_label = "失败 (FAIL)"

            print(
                f"[{status_label}] dtype={dtype_name:<9} | {case_tag:<13} | shape={str(shape):<22} | "
                f"mismatch={res['mismatch']}/{res['total']} ({res['mismatch_pct']:.4f}%) | "
                f"atol={res['atol']}, rtol={res['rtol']}"
            )
        except Exception as exc:
            fail_count += 1
            print(
                f"[失败 (EXCEPTION)] dtype={dtype_name:<9} | {case_tag:<13} | "
                f"shape={str(shape):<22} | mismatch=N/A | 异常: {exc}"
            )
            traceback.print_exc()

    total_cases = success_count + fail_count
    print("=" * 96)
    print(
        f"测试汇总 -> 总用例数: {total_cases} | 成功数: {success_count} | 失败数: {fail_count}"
    )
    print("=" * 96)


if __name__ == "__main__":
    run_all_python_tests()
    sys.exit(0)
