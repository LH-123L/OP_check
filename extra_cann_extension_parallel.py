# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.extra.cann.extension.parallel —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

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
  uint64    FAIL  实测结果错误：extract_slice取出的子块数据偏移错位(读到错误数据窗口, got[0]=150≠2), uint64下地址计算不正确
  int64     FAIL  实测结果错误：extract_slice取出的子块数据偏移错位(读到错误数据窗口, got[0]=150≠2), int64下地址计算不正确
  fp16      PASS  
  fp32      PASS  
  fp64      FAIL  'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)
  bf16      PASS  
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
def k_parallel(X, O, M: tl.constexpr, N: tl.constexpr):
    offs_m = tl.arange(0, M)
    offs_n = tl.arange(0, N)
    block = tl.load(X + offs_m[:, None] * N + offs_n[None, :])
    SUB_M: tl.constexpr = M // 2
    for s in canx.parallel(0, 2, bind_sub_block=True):
        sub = canx.extract_slice(block, (s * SUB_M, 0), (SUB_M, N), (1, 1))
        sub = sub * 2
        offs_sub_m = s * SUB_M + tl.arange(0, SUB_M)
        tl.store(O + offs_sub_m[:, None] * N + offs_n[None, :], sub)


@pytest.mark.parametrize('param_list', [
    ['uint8'],
    ['int8'],
    ['uint16'],
    ['int16'],
    ['uint32'],
    ['int32'],
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="实测结果错误：extract_slice取出的子块数据偏移错位(读到错误数据窗口, got[0]=150≠2), uint64下地址计算不正确")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="实测结果错误：extract_slice取出的子块数据偏移错位(读到错误数据窗口, got[0]=150≠2), int64下地址计算不正确")),
    ['fp16'],
    ['fp32'],
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)")),
    ['bf16'],
    ['bool'],
])
def test_case(param_list):
    dt = param_list[0]
    m, n = 128, 128
    x = test_common.mk(dt, m * n, 'seq')
    o = test_common.mk_out(dt, m * n)
    k_parallel[(1,)](x, o, M=m, N=n)
    test_common.sync()
    if not dt.startswith('fp8'):
        test_common.check(dt, o, 2 * test_common.pat_vals('seq', m * n))

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
