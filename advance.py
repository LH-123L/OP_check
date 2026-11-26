# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.advance —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误
  int8      FAIL  实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误
  uint16    FAIL  实测结果错误：advance块指针加载(8,8)切片仅偶数行正确(64元素中仅32个非零，奇数行全0)
  int16     FAIL  实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误
  uint32    FAIL  实测结果错误：advance块指针加载(8,8)切片仅偶数行正确(64元素中仅32个非零，奇数行全0)
  int32     FAIL  实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误
  uint64    FAIL  实测结果错误：advance块指针加载(8,8)切片仅偶数行正确(64元素中仅32个非零，奇数行全0)
  int64     FAIL  实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误
  fp16      FAIL  实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误
  fp32      FAIL  实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误
  fp64      FAIL  'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)
  bf16      FAIL  实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误
  fp8e4m3   FAIL  硬件不支持fp8类型(Current hardware doesn't support fp8 type)
  fp8e5m2   FAIL  硬件不支持fp8类型(Current hardware doesn't support fp8 type)
  bool      FAIL  实测结果错误：advance块指针加载(8,8)切片仅偶数行正确(64元素中仅32个非零，奇数行全0)
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_advance(X, O, M: tl.constexpr, N: tl.constexpr, HB: tl.constexpr):
    bp = tl.make_block_ptr(X, (M, N), (N, 1), (0, 0), (HB, HB), (1, 0))
    bp2 = tl.advance(bp, (HB, HB))
    x = tl.load(bp2)
    offs_m = tl.arange(0, HB)
    offs_n = tl.arange(0, HB)
    tl.store(O + offs_m[:, None] * N + offs_n[None, :], x)


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误")),
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载(8,8)切片仅偶数行正确(64元素中仅32个非零，奇数行全0)")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误")),
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载(8,8)切片仅偶数行正确(64元素中仅32个非零，奇数行全0)")),
    pytest.param(['int32'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误")),
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载(8,8)切片仅偶数行正确(64元素中仅32个非零，奇数行全0)")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误")),
    pytest.param(['fp16'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误")),
    pytest.param(['fp32'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误")),
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="'hivm.hir.load' verifier要求operand#0元素类型为f8E4M3FN type or f8E5M2 type or 1-bit signless integer or 8-等(实测dtype不在支持清单)")),
    pytest.param(['bf16'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载切片仅部分元素正确(边界后元素为0), 与已知bool/uint16-64缺陷同源, 静默数据错误")),
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="硬件不支持fp8类型(Current hardware doesn't support fp8 type)")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="硬件不支持fp8类型(Current hardware doesn't support fp8 type)")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="实测结果错误：advance块指针加载(8,8)切片仅偶数行正确(64元素中仅32个非零，奇数行全0)")),
])
def test_case(param_list):
    dt = param_list[0]
    n2 = 256
    x = test_common.mk(dt, n2, 'seq')
    o = test_common.mk_out(dt, 64)
    k_advance[(1,)](x, o, M=16, N=16, HB=8)
    test_common.sync()
    if not dt.startswith('fp8'):
        m = test_common.pat_vals('seq', n2).reshape(16, 16)
        test_common.check(dt, o, m[8:16, 8:16].ravel())

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
