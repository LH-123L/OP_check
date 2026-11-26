# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.dot —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  前端AssertionError拦截: dot整型输入中仅支持int8
  int8      PASS  
  uint16    FAIL  前端AssertionError拦截: dot不支持uint16作为操作数
  int16     FAIL  前端AssertionError拦截: dot不支持int16作为操作数
  uint32    FAIL  前端AssertionError拦截: dot不支持uint32作为操作数
  int32     FAIL  前端AssertionError拦截: dot不支持int32作为操作数
  uint64    FAIL  前端AssertionError拦截: dot不支持uint64作为操作数
  int64     FAIL  前端AssertionError拦截: dot不支持int64作为操作数
  fp16      PASS  
  fp32      PASS  
  fp64      FAIL  'arith.extf'不接受操作数类型 are cast incompatible /home/workspace/OP_tests/kernels.py:740:0: error: Failures have been detected while processing an MLIR pass
  bf16      PASS  
  fp8e4m3   FAIL  硬件不支持fp8类型(Current hardware doesn't support fp8 type)
  fp8e5m2   FAIL  硬件不支持fp8类型(Current hardware doesn't support fp8 type)
  bool      FAIL  实测结果错误：dot对bool输入编译通过但静默产出错误结果(got全为16, 期望正常矩阵乘结果), 不可用
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_dot(A, B, O, S: tl.constexpr):
    offs = tl.arange(0, S)
    a = tl.load(A + offs[:, None] * S + offs[None, :])
    b = tl.load(B + offs[:, None] * S + offs[None, :])
    c = tl.dot(a, b)
    tl.store(O + offs[:, None] * S + offs[None, :], c)


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="前端AssertionError拦截: dot整型输入中仅支持int8")),
    ['int8'],
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="前端AssertionError拦截: dot不支持uint16作为操作数")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="前端AssertionError拦截: dot不支持int16作为操作数")),
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="前端AssertionError拦截: dot不支持uint32作为操作数")),
    pytest.param(['int32'], marks=pytest.mark.xfail(reason="前端AssertionError拦截: dot不支持int32作为操作数")),
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="前端AssertionError拦截: dot不支持uint64作为操作数")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="前端AssertionError拦截: dot不支持int64作为操作数")),
    ['fp16'],
    ['fp32'],
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="'arith.extf'不接受操作数类型 are cast incompatible /home/workspace/OP_tests/kernels.py:740:0: error: Failures have been detected while processing an MLIR pass pipeline /home/workspace/OP_tests/kernels.py:744:18: error: （fp64扩展转换未实现）")),
    ['bf16'],
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="硬件不支持fp8类型(Current hardware doesn't support fp8 type)")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="硬件不支持fp8类型(Current hardware doesn't support fp8 type)")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="实测结果错误：dot对bool输入编译通过但静默产出错误结果(got全为16, 期望正常矩阵乘结果), 不可用")),
])
def test_case(param_list):
    dt = param_list[0]
    s = 16
    a = test_common.mk(dt, s * s, 'seq')
    b = test_common.mk(dt, s * s, 'alt')
    o = test_common.mk_out('fp32', s * s)
    k_dot[(1,)](a, b, o, S=s)
    test_common.sync()
    if not dt.startswith('fp8'):
        ma = test_common.pat_vals('seq', s * s).reshape(s, s)
        mb = test_common.pat_vals('alt', s * s).reshape(s, s)
        exp = (ma.astype(np.float64) @ mb.astype(np.float64)).ravel()
        test_common.check('fp32', o, exp)

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
