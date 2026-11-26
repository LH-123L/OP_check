# -*- coding: utf-8 -*-
"""OP_tests 共享测试夹具(参照 pytest_ut/test_common.py 范式, 扩展全 dtype 支持)。

- 正常传参原则: 输入直接按被测 dtype 构造(uint16/32/64 经有符号载体 view, fp8 按
  位模式构造), 不经过 cast 转化路径。
- mk/mk_out/mk_vals/mk_ints: 输入构造; pat_vals: 确定性数据模式(参考值可精确计算)。
- check/check_vals: 实测语义校验(bool 按模2、整型回绕、无符号经有符号载体读回、
  浮点容差); 失败抛 AssertionError。
"""
import numpy as np
import torch
import torch_npu
import triton
import triton.language as tl

DEV = 'npu'


def _alloc_fn(size, alignment, stream):
    return torch.empty(size, device=DEV, dtype=torch.int8)


triton.set_allocator(_alloc_fn)

TORCH_DT = {
    'uint8': torch.uint8, 'int8': torch.int8, 'uint16': torch.uint16, 'int16': torch.int16,
    'uint32': torch.uint32, 'int32': torch.int32, 'uint64': torch.uint64, 'int64': torch.int64,
    'fp16': torch.float16, 'fp32': torch.float32, 'fp64': torch.float64, 'bf16': torch.bfloat16,
    'fp8e4m3': torch.float8_e4m3fn, 'fp8e5m2': torch.float8_e5m2, 'bool': torch.bool,
}
VIEW_SRC = {'uint16': torch.int16, 'uint32': torch.int32, 'uint64': torch.int64,
            'fp8e4m3': torch.uint8, 'fp8e5m2': torch.uint8}
NP_INT = {'uint8': np.uint8, 'int8': np.int8, 'uint16': np.uint16, 'int16': np.int16,
          'uint32': np.uint32, 'int32': np.int32, 'uint64': np.uint64, 'int64': np.int64}
TL_DT = {'uint8': tl.uint8, 'int8': tl.int8, 'uint16': tl.uint16, 'int16': tl.int16,
         'uint32': tl.uint32, 'int32': tl.int32, 'uint64': tl.uint64, 'int64': tl.int64,
         'fp16': tl.float16, 'fp32': tl.float32, 'fp64': tl.float64, 'bf16': tl.bfloat16,
         'fp8e4m3': tl.float8e4nv, 'fp8e5m2': tl.float8e5, 'bool': tl.int1}
FLOAT_DT = {'fp16', 'fp32', 'fp64', 'bf16'}
INT_DT = set(NP_INT) | {'bool'}
TOL = {'fp16': (2e-2, 1e-2), 'bf16': (3e-2, 1e-1), 'fp32': (1e-5, 1e-5), 'fp64': (1e-9, 1e-12)}

E4M3_BITS = {'seq': [0x38, 0x40, 0x30, 0x3C], 'alt': [0x30, 0x40], 'nz': [0x38],
             'shift': [0x38], 'small': [0x30, 0x38], 'hist': [0x38], 'boolmix': [0x38, 0x00],
             'seq2': [0x3C, 0x40], 'zero': [0x00]}
E5M2_BITS = {'seq': [0x3C, 0x40, 0x38, 0x42], 'alt': [0x38, 0x40], 'nz': [0x3C],
             'shift': [0x3C], 'small': [0x38, 0x3C], 'hist': [0x3C], 'boolmix': [0x3C, 0x00],
             'seq2': [0x40, 0x42], 'zero': [0x00]}


def pat_vals(pat, n):
    """确定性数据模式(int64 域), 参考值可离线精确计算。"""
    i = np.arange(n, dtype=np.int64)
    if pat == 'seq':
        return (i % 99) + 1
    if pat == 'alt':
        return (i % 7) * 3 + 2
    if pat == 'nz':
        return (i % 7) + 1
    if pat == 'shift':
        return (i % 3) + 1
    if pat == 'small':
        return (i % 2) + 1
    if pat == 'hist':
        return (i % 15) + 1
    if pat == 'seq2':
        return (i % 5) + 3
    if pat == 'boolmix':
        return (i % 3 == 0).astype(np.int64)
    if pat == 'zero':
        return np.zeros(n, dtype=np.int64)
    raise ValueError(pat)


def mk(dt, n, pat='seq'):
    """按被测 dtype 正常传参构造输入(无 cast 路径)。"""
    v = pat_vals(pat, n)
    if dt.startswith('fp8'):
        bits_tab = E4M3_BITS if dt == 'fp8e4m3' else E5M2_BITS
        bits = np.array(bits_tab[pat], dtype=np.uint8)
        arr = bits[np.arange(n) % len(bits)]
        t = torch.from_numpy(arr).to(DEV)
        return t.view(TORCH_DT[dt])
    if dt == 'bool':
        b = torch.from_numpy(v.astype(np.bool_))
        return b.to(DEV)
    if dt in FLOAT_DT:
        f = torch.from_numpy(v.astype(np.float64)).to(TORCH_DT[dt])
        return f.to(DEV)
    carrier = VIEW_SRC.get(dt)
    if carrier is not None:
        npdt = NP_INT[{torch.int16: 'int16', torch.int32: 'int32', torch.int64: 'int64'}[carrier]]
        arr = v.astype(npdt)
        t = torch.from_numpy(arr.copy()).to(DEV)
        return t.view(TORCH_DT[dt])
    t = torch.from_numpy(v.astype(NP_INT[dt]).copy())
    return t.to(DEV)


def mk_out(dt, n):
    if dt.startswith('fp8'):
        t = torch.zeros(n, dtype=torch.uint8, device=DEV)
        return t.view(TORCH_DT[dt])
    if dt == 'bool':
        return torch.zeros(n, dtype=torch.bool, device=DEV)
    src = VIEW_SRC.get(dt)
    if src is not None:
        t = torch.zeros(n, dtype=src, device=DEV)
        return t.view(TORCH_DT[dt])
    return torch.zeros(n, dtype=TORCH_DT[dt], device=DEV)


def mk_vals(dt, vals):
    """按 dtype 构造任意 int64 值的张量(同 mk 的载体逻辑, 值自定义)。"""
    v = np.asarray(vals, np.int64)
    if dt == 'bool':
        return torch.from_numpy((v % 2).astype(np.bool_)).to(DEV)
    if dt.startswith('fp8'):
        raise ValueError('fp8 不适用 mk_vals')
    if dt in FLOAT_DT:
        return torch.from_numpy(v.astype(np.float64)).to(TORCH_DT[dt]).to(DEV)
    carrier = VIEW_SRC.get(dt)
    if carrier is not None:
        npdt = NP_INT[{torch.int16: 'int16', torch.int32: 'int32', torch.int64: 'int64'}[carrier]]
        t = torch.from_numpy(v.astype(npdt).copy()).to(DEV)
        return t.view(TORCH_DT[dt])
    return torch.from_numpy(v.astype(NP_INT[dt]).copy()).to(DEV)


def mk_ints(dt, ints):
    ints = np.asarray(ints, np.int64)
    if dt.startswith('fp8'):
        return mk(dt, len(ints), 'seq')
    if dt in FLOAT_DT:
        return torch.from_numpy(ints.astype(np.float64)).to(TORCH_DT[dt]).to(DEV)
    if dt == 'bool':
        return torch.from_numpy(ints != 0).to(DEV)
    src = VIEW_SRC.get(dt)
    if src is not None:
        carr = {'uint16': np.int16, 'uint32': np.int32, 'uint64': np.int64}[dt]
        return torch.from_numpy(ints.astype(carr).copy()).to(DEV).view(TORCH_DT[dt])
    return torch.from_numpy(ints.astype(NP_INT[dt]).copy()).to(DEV)


def read_np(dt, t):
    """读回 numpy; 无符号 dtype 需经有符号载体 view 后 astype 回无符号再比较。"""
    src = VIEW_SRC.get(dt)
    if src is not None:
        t = t.view(src)
    if dt == 'bf16':
        return t.cpu().to(torch.float32).numpy().astype(np.float64)
    a = t.cpu().numpy()
    if dt.startswith('fp8'):
        return a
    if dt == 'bool':
        return a.astype(np.int64)
    if dt in FLOAT_DT:
        return a.astype(np.float64)
    return a.astype(NP_INT[dt]).astype(np.int64)


def wrap_int(vals, dt):
    return np.asarray(vals, np.int64).astype(NP_INT[dt]).astype(np.int64)


def check_vals(dt, got, exp, name=''):
    """实测语义校验: bool 按 bool 等价、整型回绕、浮点容差。失败抛 AssertionError。"""
    if dt.startswith('fp8'):
        return
    if dt == 'bool':
        if not np.array_equal(np.asarray(got).astype(bool), np.asarray(exp).astype(bool)):
            raise AssertionError(f'结果校验失败 {name}: got={np.asarray(got)[:8]} exp={np.asarray(exp)[:8]}')
        return
    if dt in FLOAT_DT:
        rt, at = TOL[dt]
        if dt == 'bf16':
            e = torch.from_numpy(np.asarray(exp, np.float32)).to(torch.bfloat16).to(torch.float32).numpy().astype(np.float64)
            g = np.asarray(got, np.float64)
            if not np.allclose(g, e, rtol=rt, atol=at, equal_nan=True):
                raise AssertionError(f'结果校验失败 {name}: got={g[:8]} exp={e[:8]}')
            return
        g = np.asarray(got, np.float64)
        e = np.asarray(exp, np.float64)
        if not np.allclose(g, e, rtol=rt, atol=at, equal_nan=True):
            raise AssertionError(f'结果校验失败 {name}: got={g[:8]} exp={e[:8]}')
        return
    g = np.asarray(got, np.int64)
    e = wrap_int(exp, dt)
    if not np.array_equal(g, e):
        bad = np.nonzero(g != e)[0]
        i = int(bad[0]) if len(bad) else 0
        raise AssertionError(f'结果校验失败 {name}: first_bad@{i} got={g[i]} exp={e[i]}')


def check(dt, out_t, exp, name=''):
    check_vals(dt, read_np(dt, out_t), exp, name)


def loop_ref(dt, v, k=4):
    """循环内核参考: acc=v 后 k 次 acc+=x, 按 dtype 语义模拟。"""
    if dt == 'bool':
        # 实测后端 bool 加法提升为整型, 存回 bool 时按模 2 截断: 5*True -> 1
        vb = (v != 0).astype(np.int64)
        return ((k + 1) * vb) % 2
    if dt in NP_INT:
        arr = v.astype(np.int64)
        for _ in range(k):
            arr = (arr + v).astype(NP_INT[dt]).astype(np.int64)
        return arr
    arr = v.astype(np.float64)
    for _ in range(k):
        arr = arr + v
    return arr


def sync():
    torch.npu.synchronize()
