"""在 NPU 上验证 fp8 的除法 / 取模（对应评估表 N01：浮点除法与取模提升为 fp32）。

用法（昇腾主机，已安装 torch_npu 与 triton-ascend）:
    python npu_fp8_div_check.py

每个用例做三件事：
  1. 编译并用 tl.static_print 打印表达式在编译期推导出的 dtype；
  2. 与 torch 在 fp32 下计算的参考值比较（输入是 fp8 精确可表示的值，期望完全相等）；
  3. 编译失败时打印异常，便于对比升级前后的差异。

triton 3.6.0 | torch 2.13.0+cpu | torch_npu 2.13.0+git3dfbb2e
device: Ascend950PR_9579
[a / 2.0] COMPILE/RUN FAILED: CompilationError: at 4:8: def k_div_scalar(a_ptr, out_ptr, N: tl.constexpr):     offs = tl.arange(0, N)     a = tl.load(a_ptr + offs)     r = a / 2.0         ^ AttributeError("'triton._C.libtriton.distributed.ir.DistributedOpBu' object has no attribute 'get_fp8e4nv'")
a % a        -> dtype fp8e4nv
[a % a] out.dtype=torch.float32 match=True max|diff|=0
a(e4m3) / b(e5m2) -> dtype fp16
[a / b] out.dtype=torch.float32 match=True max|diff|=0

"""
import torch
import torch_npu  # noqa: F401  注册 npu 设备
import triton
import triton.language as tl

print(f"triton {triton.__version__} | torch {torch.__version__} | torch_npu {torch_npu.__version__}")
print(f"device: {torch.npu.get_device_name(0)}")

N = 16
# 精确可表示的 fp8 值：e4m3 与 e5m2 都能精确表示这些数
A_VALS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0] * 2
B_VALS = [1.0, 2.0, 2.0, 4.0, 3.0, 8.0, 4.0, 8.0] * 2


@triton.jit
def k_div_scalar(a_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    a = tl.load(a_ptr + offs)
    r = a / 2.0
    tl.static_print("a / 2.0      -> dtype", r.dtype)
    tl.store(out_ptr + offs, r.to(tl.float32))


@triton.jit
def k_mod_self(a_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    a = tl.load(a_ptr + offs)
    r = a % a
    tl.static_print("a % a        -> dtype", r.dtype)
    tl.store(out_ptr + offs, r.to(tl.float32))


@triton.jit
def k_div_e4_e5(a_ptr, b_ptr, out_ptr, N: tl.constexpr):
    offs = tl.arange(0, N)
    a = tl.load(a_ptr + offs)
    b = tl.load(b_ptr + offs)
    r = a / b
    tl.static_print("a(e4m3) / b(e5m2) -> dtype", r.dtype)
    tl.store(out_ptr + offs, r.to(tl.float32))


def run(name, kernel, tensors, ref):
    out = torch.empty(N, dtype=torch.float32, device="npu")
    try:
        kernel[1, 1, 1](*tensors, out, N)
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace("\n", " ")
        print(f"[{name}] COMPILE/RUN FAILED: {type(e).__name__}: {msg[:600]}")
        return
    got = out.cpu()
    ok = torch.equal(got, ref)
    diff = (got - ref).abs().max().item()
    print(f"[{name}] out.dtype={out.dtype} match={ok} max|diff|={diff:.3g}")
    if not ok:
        print("   got:", got.tolist())
        print("   ref:", ref.tolist())


def main():
    a = torch.tensor(A_VALS, dtype=torch.float32).to(torch.float8_e4m3fn).npu()
    b = torch.tensor(B_VALS, dtype=torch.float32).to(torch.float8_e5m2).npu()
    a32, b32 = a.float().cpu(), b.float().cpu()

    run("a / 2.0", k_div_scalar, (a, ), a32 / 2.0)
    run("a % a", k_mod_self, (a, ), a32 % a32)
    run("a / b", k_div_e4_e5, (a, b), a32 / b32)


if __name__ == "__main__":
    main()
