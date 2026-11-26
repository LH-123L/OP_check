# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.atomic_and —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  前端校验拦截: atomic_and不支持uint8类型
  int8      FAIL  前端校验拦截: atomic_and不支持int8类型
  uint16    FAIL  前端校验拦截: atomic_and不支持uint16类型
  int16     FAIL  前端校验拦截: atomic_and不支持int16类型
  uint32    PASS  
  int32     PASS  
  uint64    PASS  
  int64     PASS  
  fp16      FAIL  前端校验拦截: atomic_and不支持fp16类型
  fp32      FAIL  IR处理失败(该scaled格式仅Ascend 950支持, 官方单测skipif "only support in Ascend 950")
  fp64      FAIL  IR处理失败(该scaled格式仅Ascend 950支持, 官方单测skipif "only support in Ascend 950")
  bf16      FAIL  前端校验拦截: atomic_and不支持bf16类型
  fp8e4m3   FAIL  前端校验拦截: atomic_and不支持fp8e4nv类型
  fp8e5m2   FAIL  前端校验拦截: atomic_and不支持fp8e5类型
  bool      FAIL  前端校验拦截: atomic_and不支持int1类型
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_atomic_and(X, Y, N: tl.constexpr):
    offs = tl.arange(0, N)
    y = tl.load(Y + offs)
    tl.atomic_and(X + offs, y)


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持uint8类型")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持int8类型")),
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持uint16类型")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持int16类型")),
    ['uint32'],
    ['int32'],
    ['uint64'],
    ['int64'],
    pytest.param(['fp16'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持fp16类型")),
    pytest.param(['fp32'], marks=pytest.mark.xfail(reason="IR处理失败(该scaled格式仅Ascend 950支持, 官方单测skipif \"only support in Ascend 950\")")),
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="IR处理失败(该scaled格式仅Ascend 950支持, 官方单测skipif \"only support in Ascend 950\")")),
    pytest.param(['bf16'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持bf16类型")),
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持fp8e4nv类型")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持fp8e5类型")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="前端校验拦截: atomic_and不支持int1类型")),
])
def test_case(param_list):
    dt = param_list[0]
    n = 64
    x = test_common.mk(dt, n, 'seq')
    y = test_common.mk(dt, n, 'alt')
    k_atomic_and[(1,)](x, y, N=n)
    test_common.sync()
    a, b = test_common.pat_vals('seq', n), test_common.pat_vals('alt', n)
    exp = ref_vals(a, b)
    test_common.check(dt, x, exp)


def ref_vals(a, b):
    return a & b

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
