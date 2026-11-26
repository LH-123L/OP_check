# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.argmin —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     PASS  
  int8      PASS  
  uint16    FAIL  LLVM后端未实现该dtype的lowering(Not implemented)
  int16     PASS  
  uint32    FAIL  LLVM后端未实现该dtype的lowering(Not implemented)
  int32     PASS  
  uint64    FAIL  LLVM后端未实现该dtype的lowering(Not implemented)
  int64     PASS  
  fp16      PASS  
  fp32      PASS  
  fp64      FAIL  后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）
  bf16      PASS  
  fp8e4m3   FAIL  后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）
  fp8e5m2   FAIL  后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）
  bool      PASS  
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_argmin(X, O, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    tl.store(O, tl.argmin(x, 0))


@pytest.mark.parametrize('param_list', [
    ['uint8'],
    ['int8'],
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="LLVM后端未实现该dtype的lowering(Not implemented)")),
    ['int16'],
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="LLVM后端未实现该dtype的lowering(Not implemented)")),
    ['int32'],
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="LLVM后端未实现该dtype的lowering(Not implemented)")),
    ['int64'],
    ['fp16'],
    ['fp32'],
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）")),
    ['bf16'],
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="后端无法 legalize 'hfusion.isnan'（该dtype的底层实现缺失）")),
    ['bool'],
])
def test_case(param_list):
    dt = param_list[0]
    n = 64
    x = test_common.mk(dt, n, 'seq')
    o = test_common.mk_out('int32', 1)
    k_argmin[(1,)](x, o, N=n)
    test_common.sync()
    v = test_common.pat_vals('seq', n)

    if dt == 'bool':
        v = v.astype(np.bool_)  # bool 输入为全 True 退化模式
    exp = int(np.argmin(v))
    test_common.check('int32', o, [exp])

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
