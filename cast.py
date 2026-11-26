# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.cast —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     PASS  
  int8      PASS  
  uint16    FAIL  后端vcast不支持该转换: float_to_uint32_t_truncmode
  int16     PASS  
  uint32    FAIL  后端vcast不支持该转换: float_to_uint32_t_truncmode
  int32     PASS  
  uint64    FAIL  后端vcast不支持该转换: float_to_uint64_t_truncmode
  int64     PASS  
  fp16      PASS  
  fp32      PASS  
  fp64      FAIL  LLVM后端不支持该dtype的ExtFOp转换lowering到hfusion
  bf16      PASS  
  fp8e4m3   FAIL  LLVM后端不支持该dtype的TruncFOp转换lowering到hfusion
  fp8e5m2   FAIL  LLVM后端不支持该dtype的TruncFOp转换lowering到hfusion
  bool      PASS  
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_cast(X, O, N: tl.constexpr, DT: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    tl.store(O + offs, x.to(DT))


@pytest.mark.parametrize('param_list', [
    ['uint8'],
    ['int8'],
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="后端vcast不支持该转换: float_to_uint32_t_truncmode")),
    ['int16'],
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="后端vcast不支持该转换: float_to_uint32_t_truncmode")),
    ['int32'],
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="后端vcast不支持该转换: float_to_uint64_t_truncmode")),
    ['int64'],
    ['fp16'],
    ['fp32'],
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="LLVM后端不支持该dtype的ExtFOp转换lowering到hfusion")),
    ['bf16'],
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="LLVM后端不支持该dtype的TruncFOp转换lowering到hfusion")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="LLVM后端不支持该dtype的TruncFOp转换lowering到hfusion")),
    ['bool'],
])
def test_case(param_list):
    # cast 算子本身即转型语义: fp32 输入正常传参, 目标 dtype 为被测项
    dt = param_list[0]
    n = 64
    x = test_common.mk('fp32', n, 'seq')
    o = test_common.mk_out(dt, n)
    k_cast[(1,)](x, o, N=n, DT=test_common.TL_DT[dt])
    test_common.sync()
    if dt.startswith('fp8'):
        return
    v = test_common.pat_vals('seq', n)
    if dt in test_common.FLOAT_DT:
        exp = v.astype(np.float64)
    elif dt == 'bool':
        exp = (v != 0).astype(np.int64)
    else:
        exp = v
    test_common.check(dt, o, exp)

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
