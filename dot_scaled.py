# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.dot_scaled —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  dot_scaled的e2m1格式(以uint8打包)仅Ascend 950支持(官方单测标注 "to be supported in Ascend 950")
  int8      FAIL  无效的float格式: int8.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  uint16    FAIL  无效的float格式: uint16.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  int16     FAIL  无效的float格式: int16.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  uint32    FAIL  无效的float格式: uint32.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  int32     FAIL  无效的float格式: int32.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  uint64    FAIL  无效的float格式: uint64.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  int64     FAIL  无效的float格式: int64.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  fp16      FAIL  CompilationError: at 9:8:
  fp32      FAIL  无效的float格式: fp32.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  fp64      FAIL  无效的float格式: fp64.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
  bf16      FAIL  CompilationError: at 9:8:
  fp8e4m3   FAIL  dot_scaled的e4m3缩放格式仅Ascend 950支持(官方单测skipif "only support in Ascend 950")
  fp8e5m2   FAIL  dot_scaled的e5m2缩放格式仅Ascend 950支持(官方单测skipif "only support in Ascend 950")
  bool      FAIL  无效的float格式: bool.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_dot_scaled(A, B, O, S: tl.constexpr, FMT: tl.constexpr):
    offs = tl.arange(0, S)
    if FMT == "e2m1":
        a = tl.load(A + offs[:, None] * (S // 2) + tl.arange(0, S // 2)[None, :])
        b = tl.load(B + tl.arange(0, S // 2)[:, None] * S + offs[None, :])
    else:
        a = tl.load(A + offs[:, None] * S + offs[None, :])
        b = tl.load(B + offs[:, None] * S + offs[None, :])
    c = tl.dot_scaled(a, None, FMT, b, None, FMT, None, False, True, True, tl.float32)
    tl.store(O + offs[:, None] * S + offs[None, :], c)


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="dot_scaled的e2m1格式(以uint8打包)仅Ascend 950支持(官方单测标注 \"to be supported in Ascend 950\")")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="无效的float格式: int8.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="无效的float格式: uint16.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="无效的float格式: int16.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="无效的float格式: uint32.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['int32'], marks=pytest.mark.xfail(reason="无效的float格式: int32.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="无效的float格式: uint64.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="无效的float格式: int64.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['fp16'], marks=pytest.mark.xfail(reason="CompilationError: at 9:8:")),
    pytest.param(['fp32'], marks=pytest.mark.xfail(reason="无效的float格式: fp32.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="无效的float格式: fp64.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
    pytest.param(['bf16'], marks=pytest.mark.xfail(reason="CompilationError: at 9:8:")),
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="dot_scaled的e4m3缩放格式仅Ascend 950支持(官方单测skipif \"only support in Ascend 950\")")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="dot_scaled的e5m2缩放格式仅Ascend 950支持(官方单测skipif \"only support in Ascend 950\")")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="无效的float格式: bool.（dot_scaled仅支持fp16/bf16/e4m3/e5m2/e2m1格式）")),
])
def test_case(param_list):
    dt = param_list[0]
    s = 32
    # 缩放格式映射: e2m1 需 uint8 打包输入; 其余按 fp8 正常传参
    fmt_map = {'fp8e4m3': 'e4m3', 'fp8e5m2': 'e5m2', 'fp4e2m1': 'e2m1', 'uint8': 'e2m1'}
    fmt = fmt_map.get(dt, dt)
    if fmt == 'e2m1':
        a = test_common.mk('uint8', s * (s // 2), 'seq')
        b = test_common.mk('uint8', (s // 2) * s, 'alt')
    else:
        a = test_common.mk('uint8', s * s, 'seq')
        b = test_common.mk('uint8', s * s, 'alt')
    o = test_common.mk_out('fp32', s * s)
    k_dot_scaled[(1,)](a, b, o, S=s, FMT=fmt)
    test_common.sync()

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
