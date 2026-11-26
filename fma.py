# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.fma —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  'math.fma' op operand#0要求floating-point-like
  int8      FAIL  'math.fma' op operand#0要求floating-point-like
  uint16    FAIL  'math.fma' op operand#0要求floating-point-like
  int16     FAIL  'math.fma' op operand#0要求floating-point-like
  uint32    FAIL  'math.fma' op operand#0要求floating-point-like
  int32     FAIL  'math.fma' op operand#0要求floating-point-like
  uint64    FAIL  'math.fma' op operand#0要求floating-point-like
  int64     FAIL  'math.fma' op operand#0要求floating-point-like
  fp16      PASS  
  fp32      PASS  
  fp64      FAIL  'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)
  bf16      PASS  
  fp8e4m3   FAIL  硬件不支持fp8类型(Current hardware doesn't support fp8 type)
  fp8e5m2   FAIL  硬件不支持fp8类型(Current hardware doesn't support fp8 type)
  bool      FAIL  'math.fma' op operand#0要求floating-point-like
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_fma(X, Y, Z, O, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    y = tl.load(Y + offs)
    z = tl.load(Z + offs)
    tl.store(O + offs, tl.fma(x, y, z))


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
    pytest.param(['int32'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
    ['fp16'],
    ['fp32'],
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)")),
    ['bf16'],
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="硬件不支持fp8类型(Current hardware doesn't support fp8 type)")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="硬件不支持fp8类型(Current hardware doesn't support fp8 type)")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="'math.fma' op operand#0要求floating-point-like")),
])
def test_case(param_list):
    dt = param_list[0]
    n = 64
    x = test_common.mk(dt, n, 'seq')
    y = test_common.mk(dt, n, 'alt')
    z = test_common.mk(dt, n, 'seq2')
    o = test_common.mk_out(dt, n)
    k_fma[(1,)](x, y, z, o, N=n)
    test_common.sync()
    if not dt.startswith('fp8'):
        a, b, c = (test_common.pat_vals('seq', n), test_common.pat_vals('alt', n),
                   test_common.pat_vals('seq2', n))
        test_common.check(dt, o, a * b + c)

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
