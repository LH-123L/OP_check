# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.clamp —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  前端拦截: clamp仅支持浮点类型, 不支持uint8
  int8      FAIL  前端拦截: clamp仅支持浮点类型, 不支持int8
  uint16    FAIL  前端拦截: clamp仅支持浮点类型, 不支持uint16
  int16     FAIL  前端拦截: clamp仅支持浮点类型, 不支持int16
  uint32    FAIL  前端拦截: clamp仅支持浮点类型, 不支持uint32
  int32     FAIL  前端拦截: clamp仅支持浮点类型, 不支持int32
  uint64    FAIL  前端拦截: clamp仅支持浮点类型, 不支持uint64
  int64     FAIL  前端拦截: clamp仅支持浮点类型, 不支持int64
  fp16      PASS  
  fp32      PASS  
  fp64      FAIL  后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）
  bf16      PASS  
  fp8e4m3   FAIL  后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）
  fp8e5m2   FAIL  后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）
  bool      FAIL  前端拦截: clamp仅支持浮点类型, 不支持int8
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_clamp(X, MN, MX, O, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    mn = tl.load(MN + offs)
    mx = tl.load(MX + offs)
    tl.store(O + offs, tl.clamp(x, mn, mx))


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持uint8")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持int8")),
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持uint16")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持int16")),
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持uint32")),
    pytest.param(['int32'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持int32")),
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持uint64")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持int64")),
    ['fp16'],
    ['fp32'],
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）")),
    ['bf16'],
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="前端拦截: clamp仅支持浮点类型, 不支持int8")),
])
def test_case(param_list):
    dt = param_list[0]
    n = 64
    v = test_common.pat_vals('seq', n)
    x = test_common.mk_ints(dt, v)
    mn = test_common.mk_ints(dt, v - 10)
    mx = test_common.mk_ints(dt, v + 10)
    o = test_common.mk_out(dt, n)
    k_clamp[(1,)](x, mn, mx, o, N=n)
    test_common.sync()
    if dt.startswith('fp8'):
        return
    test_common.check(dt, o, v)

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
