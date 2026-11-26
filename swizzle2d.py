# 算子 dtype 支持度测试(参照 triton-ascend pytest_ut/test_abs.py 范式生成)
# Copyright (c) 2026. All rights reserved.
"""算子: triton.language.swizzle2d —— A3(Atlas A2/A3) dtype 支持度测试(参照 pytest_ut/test_abs.py 范式)

本文件由 gen_pytest_ut.py 生成, 结构: 参考实现 → kernel → parametrize → test_case, 供人工复检:
  - 正常传参原则: 输入直接按被测 dtype 构造(无 cast 转化路径), kernel 为实测基线所用版本
  - 基线(2026-11 A3)不支持的 dtype 以 pytest.mark.xfail 标注实测理由,
    后端修复后 xfail 将转 XPASS, 自动暴露支持面变化

实测基线(2026-11 A3):
  uint8     FAIL  前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持
  int8      PASS  
  uint16    FAIL  前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持
  int16     PASS  
  uint32    FAIL  前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持
  int32     PASS  
  uint64    FAIL  前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持
  int64     PASS  
  fp16      FAIL  前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持
  fp32      FAIL  前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持
  fp64      FAIL  前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持
  bf16      FAIL  前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持
  fp8e4m3   FAIL  CompilationError: at 6:19:
  fp8e5m2   FAIL  CompilationError: at 6:19:
  bool      PASS  
"""

import triton
import triton.language as tl
import numpy as np
import torch
import pytest
import test_common


@triton.jit
def k_swizzle2d(II, JJ, OI, N: tl.constexpr):
    # 正常传参: 从内存 load DT 索引张量, swizzle2d 结果以 DT store
    offs = tl.arange(0, N)
    ii = tl.load(II + offs)
    jj = tl.load(JJ + offs)
    new_i, new_j = tl.swizzle2d(ii, jj, 8, 8, 4)
    tl.store(OI + offs, new_i)


@pytest.mark.parametrize('param_list', [
    pytest.param(['uint8'], marks=pytest.mark.xfail(reason="前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持")),
    ['int8'],
    pytest.param(['uint16'], marks=pytest.mark.xfail(reason="前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持")),
    ['int16'],
    pytest.param(['uint32'], marks=pytest.mark.xfail(reason="前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持")),
    ['int32'],
    pytest.param(['uint64'], marks=pytest.mark.xfail(reason="前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持")),
    ['int64'],
    pytest.param(['fp16'], marks=pytest.mark.xfail(reason="前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持")),
    pytest.param(['fp32'], marks=pytest.mark.xfail(reason="前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持")),
    pytest.param(['fp64'], marks=pytest.mark.xfail(reason="前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持")),
    pytest.param(['bf16'], marks=pytest.mark.xfail(reason="前端TypeError unexpected type fp32：swizzle2d内部计算group_id时该索引dtype不被支持")),
    pytest.param(['fp8e4m3'], marks=pytest.mark.xfail(reason="CompilationError: at 6:19:")),
    pytest.param(['fp8e5m2'], marks=pytest.mark.xfail(reason="CompilationError: at 6:19:")),
    ['bool'],
])
def test_case(param_list):
    # 正常传参: 从内存 load DT 索引张量, swizzle2d 结果以 DT store
    dt = param_list[0]
    n = 64
    if dt.startswith('fp8'):
        b = torch.zeros(n, dtype=torch.uint8, device='npu').view(test_common.TORCH_DT[dt])
        k_swizzle2d[(1,)](b, b, b, N=n)
        test_common.sync()
        return
    iv = test_common.pat_vals('seq', n) % 8
    jv = test_common.pat_vals('alt', n) % 8
    ii = test_common.mk_vals(dt, iv)
    jj = test_common.mk_vals(dt, jv)
    oi = test_common.mk_out(dt, n)
    k_swizzle2d[(1,)](ii, jj, oi, N=n)
    test_common.sync()
    # 参考公式移植自 triton/language/standard.py
    ij = iv * 8 + jv
    group_id = ij // 32
    off_i = group_id * 4
    size_g = np.minimum(8 - off_i, 4)
    ij2 = ij % 32
    exp = off_i + ij2 % size_g
    if dt == 'bool':
        exp = exp % 2
    test_common.check(dt, oi, exp)

if __name__ == '__main__':
    # 直跑模式: 逐 dtype 执行并打印(与基线比对见文件头 docstring)
    for d in ['uint8', 'int8', 'uint16', 'int16', 'uint32', 'int32', 'uint64', 'int64', 'fp16', 'fp32', 'fp64', 'bf16', 'fp8e4m3', 'fp8e5m2', 'bool']:
        try:
            test_case([d])
            print(f'{d}: PASS')
        except Exception as e:
            print(f'{d}: FAIL {type(e).__name__}: {str(e)[:160]}')
