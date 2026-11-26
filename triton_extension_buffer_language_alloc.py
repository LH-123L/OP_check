# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.extension.buffer.language.alloc —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     PASS  
  int8      PASS  
  uint16    PASS  
  int16     PASS  
  uint32    PASS  
  int32     PASS  
  uint64    PASS  
  int64     PASS  
  fp16      PASS  
  fp32      PASS  
  fp64      PASS  
  bf16      PASS  
  fp8e4m3   PASS  
  fp8e5m2   PASS  
  bool      FAIL  CompilationError: at 2:4:
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common

import triton.extension.buffer.language as bl
import triton.language.extra.cann.extension.core as al

@triton.jit
def k_buf_alloc(X, O, N: tl.constexpr, DT: tl.constexpr):
    bl.alloc(DT, [N])
    bl.alloc(DT, [N, N], al.ascend_address_space.UB)
    offs = tl.arange(0, N)
    tl.store(O + offs, tl.load(X + offs))


@pytest.mark.parametrize('param_list', [
    ['uint8'],
    ['int8'],
    ['uint16'],
    ['int16'],
    ['uint32'],
    ['int32'],
    ['uint64'],
    ['int64'],
    ['fp16'],
    ['fp32'],
    ['fp64'],
    ['bf16'],
    ['fp8e4m3'],
    ['fp8e5m2'],
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="CompilationError: at 2:4:")),
])
def test_case(param_list):
    # buffer alloc: 被测 dtype 作为 alloc 类型参数, 主体走 int32 正常路径
    dt = param_list[0]
    n = 64
    x = test_common.mk('int32', n, 'seq')
    o = test_common.mk_out('int32', n)
    k_buf_alloc[(1,)](x, o, N=n, DT=test_common.TL_DT[dt])
    test_common.sync()
    test_common.check('int32', o, test_common.pat_vals('seq', n))

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
