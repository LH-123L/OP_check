# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.extra.cann.extension.index_select_simd —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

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
  fp64      FAIL  'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)
  bf16      PASS  
  fp8e4m3   FAIL  硬件不支持fp8类型(Current hardware doesn't support fp8 type)
  fp8e5m2   FAIL  硬件不支持fp8类型(Current hardware doesn't support fp8 type)
  bool      PASS  
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common

import triton.language.extra.cann.extension as canx

@triton.jit
def k_index_select_simd(X, I, O, V: tl.constexpr, E: tl.constexpr, B: tl.constexpr):
    indices = tl.load(I + tl.arange(0, B))
    emb = canx.index_select_simd(src=X, dim=0, index=indices, src_shape=(V, E), src_offset=(-1, 0),
                                 read_shape=(-1, E))
    offs = tl.arange(0, B)[:, None] * E + tl.arange(0, E)[None, :]
    tl.store(O + offs, emb)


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
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)")),
    ['bf16'],
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="硬件不支持fp8类型(Current hardware doesn't support fp8 type)")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="硬件不支持fp8类型(Current hardware doesn't support fp8 type)")),
    ['bool'],
])
def test_case(param_list):
    dt = param_list[0]
    v, e, b = 10, 8, 5
    x = test_common.mk(dt, v * e, 'seq')
    i = torch.tensor([0, 2, 4, 6, 1], dtype=torch.int32, device='npu')
    o = test_common.mk_out(dt, b * e)
    k_index_select_simd[(1,)](x, i, o, V=v, E=e, B=b)
    test_common.sync()
    if not dt.startswith('fp8'):
        m = test_common.pat_vals('seq', v * e).reshape(v, e)
        test_common.check(dt, o, m[[0, 2, 4, 6, 1]].ravel())

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
