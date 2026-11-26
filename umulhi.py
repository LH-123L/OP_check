# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.umulhi —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为uint8
  int8      FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为int8
  uint16    FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为uint16
  int16     FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为int16
  uint32    PASS  
  int32     PASS  
  uint64    FAIL  'hivm.hir.vmulextui' op未通过MLIR verifier校验（dtype不支持）
  int64     FAIL  'hivm.hir.vmulextui' op未通过MLIR verifier校验（dtype不支持）
  fp16      FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp16
  fp32      FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp32
  fp64      FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp64
  bf16      FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为bf16
  fp8e4m3   FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp8e4nv
  fp8e5m2   FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp8e5
  bool      FAIL  前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为int1
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_umulhi(X, Y, O, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    tl.store(O + offs, tl.umulhi(x, y))


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为uint8")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为int8")),
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为uint16")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为int16")),
    ['uint32'],
    ['int32'],
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="'hivm.hir.vmulextui' op未通过MLIR verifier校验（dtype不支持）")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="'hivm.hir.vmulextui' op未通过MLIR verifier校验（dtype不支持）")),
    pytest.param(['fp16'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp16")),
    pytest.param(['fp32'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp32")),
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp64")),
    pytest.param(['bf16'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为bf16")),
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp8e4nv")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为fp8e5")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="前端dtype白名单校验失败: 期望['int32', 'int64', 'uint32', 'uint64'], 实际为int1")),
])
def test_case(param_list):
    dt = param_list[0]
    n = 64
    x = test_common.mk(dt, n, 'seq')
    y = test_common.mk(dt, n, 'alt')
    od = dt
    o = test_common.mk_out(od, n)
    k_umulhi[(1,)](x, y, o, N=n)
    test_common.sync()
    a, b = test_common.pat_vals('seq', n), test_common.pat_vals('alt', n)
    if dt == 'bool':
        a, b = a.astype(np.bool_), b.astype(np.bool_)  # bool 输入全 True 退化
    exp = ref_vals(a, b)
    if od.startswith('fp8'):
        return
    test_common.check(od, o, exp)


def ref_vals(a, b):
    return (np.asarray(a, np.int64) * np.asarray(b, np.int64)) >> 32

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
