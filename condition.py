# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.condition —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     PASS  
  int8      PASS  
  uint16    PASS  
  int16     PASS  
  uint32    FAIL  后端vcast不支持该转换: uint32_t_to_uint64_t_rintmode
  int32     PASS  
  uint64    PASS  
  int64     PASS  
  fp16      PASS  
  fp32      PASS  
  fp64      FAIL  'hivm.hir.vbrc' verifier要求operand#0元素类型为8-bit signless integer or 8-bit unsigned integer or 16-bit s等(实测dtype不在支持清单)
  bf16      PASS  
  fp8e4m3   FAIL  前端不支持该dtype参与此运算: unexpected type fp8e4nv
  fp8e5m2   FAIL  前端不支持该dtype参与此运算: unexpected type fp8e5
  bool      PASS  
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_condition(X, O, N: tl.constexpr):
    offs = tl.arange(0, N)
    x = tl.load(X + offs)
    acc = x
    cnt = tl.zeros([1], tl.int32)
    one = tl.full([1], 1, tl.int32)
    lim = tl.full([1], 2, tl.int32)
    c = tl.reduce((x > 0).to(tl.int32), 0, _min_fn) > 0
    while tl.condition(c, disable_licm=False):
        acc = acc + acc
        cnt = cnt + one
        c = tl.min(cnt) < 2
    tl.store(O + offs, acc)


@triton.jit
def _min_fn(a, b):
    return tl.minimum(a, b)

@pytest.mark.parametrize('param_list', [
    ['uint8'],
    ['int8'],
    ['uint16'],
    ['int16'],
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="后端vcast不支持该转换: uint32_t_to_uint64_t_rintmode")),
    ['int32'],
    ['uint64'],
    ['int64'],
    ['fp16'],
    ['fp32'],
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="'hivm.hir.vbrc' verifier要求operand#0元素类型为8-bit signless integer or 8-bit unsigned integer or 16-bit s等(实测dtype不在支持清单)")),
    ['bf16'],
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="前端不支持该dtype参与此运算: unexpected type fp8e4nv")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="前端不支持该dtype参与此运算: unexpected type fp8e5")),
    ['bool'],
])
def test_case(param_list):
    dt = param_list[0]
    n = 64
    x = test_common.mk(dt, n, 'seq')
    o = test_common.mk_out('int32', n)
    k_condition[(1,)](x, o, N=n)
    test_common.sync()
    # while 循环翻倍两次(cnt: 0->1->2), 结果 = 4 * x(正数输入)
    v = test_common.pat_vals('seq', n)
    if dt == 'bool':
        exp = np.full(n, 4, np.int64)  # bool 输入全 True(x=1), 4*x 恒为 4
    elif dt in test_common.NP_INT:
        exp = (4 * v.astype(np.int64)).astype(test_common.NP_INT[dt]).astype(np.int64)
    else:
        exp = 4 * v.astype(np.float64)
    test_common.check('int32', o, exp)

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
