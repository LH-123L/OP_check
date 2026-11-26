# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.atomic_cas —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)
  int8      FAIL  前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)
  uint16    PASS  
  int16     PASS  
  uint32    PASS  
  int32     PASS  
  uint64    PASS  
  int64     PASS  
  fp16      PASS  
  fp32      PASS  
  fp64      FAIL  'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)
  bf16      PASS  
  fp8e4m3   FAIL  前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)
  fp8e5m2   FAIL  前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)
  bool      FAIL  前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_atomic_cas(X, Y, Z, N: tl.constexpr):
    offs = tl.arange(0, N)
    cmp = tl.load(Y + offs)
    val = tl.load(Z + offs)
    tl.atomic_cas(X + offs, cmp, val)


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)")),
    ['uint16'],
    ['int16'],
    ['uint32'],
    ['int32'],
    ['uint64'],
    ['int64'],
    ['fp16'],
    ['fp32'],
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)")),
    ['bf16'],
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_cas仅支持16/32/64位宽的元素(实测dtype位宽不满足)")),
])
def test_case(param_list):
    dt = param_list[0]
    n = 64
    x = test_common.mk(dt, n, 'seq')
    cmp_ = test_common.mk(dt, n, 'seq')
    val = test_common.mk(dt, n, 'seq2')
    k_atomic_cas[(1,)](x, cmp_, val, N=n)
    test_common.sync()
    if not dt.startswith('fp8'):
        test_common.check(dt, x, test_common.pat_vals('seq2', n))

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
