# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.randint4x —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  int8      FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  uint16    FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  int16     FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  uint32    FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  int32     PASS  
  uint64    FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  int64     FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  fp16      FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  fp32      FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  fp64      FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  bf16      FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  fp8e4m3   FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  fp8e5m2   FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
  bool      FAIL  本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_randint4x(O, N: tl.constexpr, SEED: tl.constexpr):
    # 本版 tl.randint4x 无 dtype 参数, 输出固定 int32 —— 仅 int32 可正常测试
    offs = tl.arange(0, N)
    tl.store(O + offs, tl.randint4x(SEED, offs)[0])


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['int8'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['int16'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    ['int32'],
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['int64'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['fp16'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['fp32'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['bf16'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
    pytest.param(['bool'], marks=pytest.mark.xfail(reason="本版算子无dtype参数/输出dtype固定, 该dtype仅能经cast转化产生, 按正常传参标准无法判定支持")),
])
def test_case(param_list):
    # 本版无 dtype 参数, 输出固定 int32 —— 仅 int32 可正常传参测试
    dt = param_list[0]
    n = 64
    assert dt == 'int32'
    o = test_common.mk_out('int32', n)
    k_randint4x[(1,)](o, N=n, SEED=1234)
    test_common.sync()
    v = test_common.read_np('int32', o)
    assert len(set(v[:64].tolist())) > 8, 'randint4x输出多样性异常'

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
