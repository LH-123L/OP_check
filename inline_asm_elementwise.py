# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.inline_asm_elementwise —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  后端仅支持int64参与inline.
  int8      FAIL  后端仅支持int64参与inline.
  uint16    FAIL  后端仅支持int64参与inline.
  int16     FAIL  后端仅支持int64参与inline.
  uint32    FAIL  后端仅支持int64参与inline.
  int32     FAIL  后端仅支持int64参与inline.
  uint64    FAIL  后端仅支持int64参与inline.
  int64     FAIL  后端仅支持int64参与inline.
  fp16      FAIL  后端仅支持int64参与inline.
  fp32      FAIL  后端仅支持int64参与inline.
  fp64      FAIL  'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)
  bf16      FAIL  后端仅支持int64参与inline.
  fp8e4m3   FAIL  'llvm.inline_asm' op operand#0要求variadic of LLVM dialect-compatible type
  fp8e5m2   FAIL  'llvm.inline_asm' op operand#0要求variadic of LLVM dialect-compatible type
  bool      FAIL  后端仅支持int64参与inline.
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_inline_asm(X, O, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    y = tl.inline_asm_elementwise("add $0, $1, $1", "=r,r", [x], dtype=x.dtype, is_pure=True, pack=1)
    tl.store(O + offs, y)


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['int32'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['fp16'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['fp32'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)")),
    pytest.param(['bf16'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="'llvm.inline_asm' op operand#0要求variadic of LLVM dialect-compatible type")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="'llvm.inline_asm' op operand#0要求variadic of LLVM dialect-compatible type")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="后端仅支持int64参与inline.")),
])
def test_case(param_list):
    dt = param_list[0]
    n = 64
    x = test_common.mk(dt, n, 'seq')
    o = test_common.mk_out(dt, n)
    k_inline_asm[(1,)](x, o, N=n)
    test_common.sync()
    # 内联 asm "add $0, $1, $1" 语义为 x + x = 2x
    if dt in test_common.INT_DT and dt != 'bool' and not dt.startswith('fp8'):
        exp = 2 * np.asarray(test_common.pat_vals('seq', n), np.int64)
    elif dt in test_common.FLOAT_DT:
        exp = 2 * test_common.pat_vals('seq', n).astype(np.float64)
    else:
        return
    test_common.check(dt, o, exp)

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
