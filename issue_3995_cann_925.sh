#!/usr/bin/env bash
# 在 CANN 9.2.5 + torch_npu 环境复现 triton-ascend issue #3995（launcher_profiler.h 编译失败），
# 并收集 msprof 头文件内容。产物全部写入 ./cann925_repro_out/
# 用法: bash cann925_repro.sh [/path/to/triton-ascend]
set -u
TA_DIR="${1:-$HOME/triton-ascend}"
OUT="$PWD/cann925_repro_out"
mkdir -p "$OUT"
ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend}"
CANN="${ASCEND_TOOLKIT_HOME:-$ASCEND_HOME_PATH/ascend-toolkit/latest}"

echo "== 1. 记录环境"
{
  echo "date: $(date)"
  echo "host: $(hostname)"
  echo "kernel: $(uname -a)"
  echo "CANN root: $CANN"
  for f in "$CANN/version.cfg" "$CANN/ascend_toolkit_install.info" "$CANN/../version.info"; do
    [ -f "$f" ] && { echo "--- $f"; cat "$f"; }
  done
  echo "--- compiler"; c++ --version | head -1
  echo "--- python"; python --version
  python -c "import torch, torch_npu; print('torch', torch.__version__); print('torch_npu', torch_npu.__version__); print('device', torch.npu.get_device_name(0))" 2>&1
  python -c "import triton; print('triton', triton.__version__, triton.__file__)" 2>&1
  echo "--- npu-smi"; npu-smi info 2>&1 | head -20
} > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"

echo "== 2. 收集 msprof 头文件"
HDR="$OUT/cann925_headers"
mkdir -p "$HDR"
INC_DIRS=()
for d in "$CANN/include" "$CANN/pkg_inc"; do [ -d "$d" ] && INC_DIRS+=("$d"); done
grep -rlE 'MSPROF_GE_TASK_TYPE|Msprof' "${INC_DIRS[@]}" --include='*.h' 2>/dev/null > "$OUT/msprof_header_files.list"
echo "header count: $(wc -l < "$OUT/msprof_header_files.list")"
while read -r f; do
  rel="${f#$CANN/}"
  mkdir -p "$HDR/$(dirname "$rel")"
  cp "$f" "$HDR/$rel"
done < "$OUT/msprof_header_files.list"
{
  echo "### MSPROF_GE_TASK_TYPE 定义"
  grep -rn 'MSPROF_GE_TASK_TYPE' "${INC_DIRS[@]}" --include='*.h' 2>/dev/null
  echo
  echo "### Msprof API 声明"
  grep -rnE 'Msprof(RegisterCallback|SysCycleTime|GetHashId|Api|Init|Finalize|Reporter)' "${INC_DIRS[@]}" --include='*.h' 2>/dev/null
  echo
  echo "### 版本宏"
  grep -rnE '#define +(CANN|ASCEND|MSprof|MSPROF)[A-Za-z_]*(VERSION|VER)[A-Za-z_]* ' "${INC_DIRS[@]}" --include='*.h' 2>/dev/null | head -30
} > "$OUT/headers_report.txt" 2>&1
cat "$OUT/headers_report.txt"

echo "== 3. 通过 TA 真实路径复现（launcher JIT 编译）"
export TRITON_CACHE_DIR="$OUT/triton_cache"
cat > "$OUT/repro_kernel.py" <<'PY'
import torch, torch_npu, triton, triton.language as tl

@triton.jit
def k(x):
    tl.store(x + tl.arange(0, 16), 1.0)

x = torch.zeros(16, dtype=torch.float32, device="npu")
try:
    k[1, 1, 1](x)
    print("LAUNCH OK", x[:2].cpu())
except Exception as e:
    print("LAUNCH FAILED:", type(e).__name__)
    print(str(e))
PY
python "$OUT/repro_kernel.py" > "$OUT/ta_repro.log" 2>&1
tail -c 6000 "$OUT/ta_repro.log"

echo "== 4. 手工重编译（去掉 -w，拿到全部报错）"
python - "$OUT/ta_repro.log" "$OUT/manual_compile.log" <<'PY'
import ast, re, subprocess, sys
log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
m = re.search(r"cmd=\[(.*?)\]\s*$", log, re.S)
out = open(sys.argv[2], "w", encoding="utf-8")
if not m:
    out.write("no compile command found in log (launch may have succeeded)\n")
    sys.exit(0)
cmd = [ast.literal_eval(t.strip()) for t in m.group(1).split(", ") if t.strip()]
cmd = [c for c in cmd if c != "-w"]
out.write(" ".join(cmd) + "\n\n")
r = subprocess.run(cmd, capture_output=True, text=True)
out.write(r.stderr + "\n[returncode=%d]\n" % r.returncode)
print(r.stderr[-4000:])
PY

echo "== 5. 无 NPU 主机的近似检查（直接编译 launcher_runtime.cpp，可能缺少部分宏定义）"
SRC="$TA_DIR/third_party/ascend/backend/launcher_src/launcher_runtime.cpp"
if [ -f "$SRC" ]; then
  PY_INC=$(python -c "import sysconfig;print(sysconfig.get_paths()['include'])")
  PYBIND_INC=$(python -c "import pybind11;print(pybind11.get_include())" 2>/dev/null)
  INC=""; for d in "$CANN/pkg_inc" "$CANN/pkg_inc/profiling" "$CANN/include" "$CANN/include/experiment" "$CANN/include/experiment/msprof"; do [ -d "$d" ] && INC="$INC -I$d"; done
  c++ -std=c++17 -fPIC -c "$SRC" -o "$OUT/launcher_runtime.o" \
     -I"$TA_DIR/third_party/ascend/backend/launcher_src" -I"$TA_DIR/third_party/ascend/backend" \
     -I"$PY_INC" ${PYBIND_INC:+-I"$PYBIND_INC"} $INC > "$OUT/standalone_compile.log" 2>&1
  echo "standalone returncode: $?"
  grep -n 'error' "$OUT/standalone_compile.log" | head -30
fi

echo "done -> $OUT"
