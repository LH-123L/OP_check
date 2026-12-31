# OP_check
Triton-Ascend OP支持类型检查

09tl.split：递归拆分与 16 位打包
基础 split 有实现。需验证递归拆分与 uint16 位转换、uint32 移位和打包联用时能否逐位还原。

请 TA 回复
按 A2/A3、950 反馈 .to 实际表达式的编译及逐字节结果，单列直接 tl.cast 的限制。
社区改了什么
2.13/2.14 的运行时 helper 已使用单次 split。2.15 的 #190594、#191775 为归约后处理和分阶段打包引入交错读取与递归拆分。2.16 的 #200464 在 factor 为大于 2 的 2 的幂且输入为 int16 / uint16 / FP16 / BF16 时，先将两个半字打包到 uint32，再递归拆分。factor=2 和 FP32 是非打包对照。

PR #190594 · 81d0d1099cd
PR #191775 · 4de1b12c0ef
PR #200464 · 6c9a3b578d9
TA 3.6.0 的实现与边界
TA 的 split 要求末维为 2，返回两路并去掉该维；Ascend 已注册 SplitConverter。A2/A3 对直接 tl.cast 的无符号目标有额外限制，社区发射的是 tensor.to，入口检查不同。uint32 移位和按位或的支持表也未完全覆盖这组操作。不能只因表格缺项就推断设备失败。

factor=4、FP16 · 简化打包与拆回
lo, hi = tl.split(tl.reshape(x.to(tl.uint16, bitcast=True), (2, 2)))
packed = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
left, right = tl.split(packed)
low16  = left.to(tl.uint16).to(tl.float16, bitcast=True)
high16 = (left >> 16).to(tl.uint16).to(tl.float16, bitcast=True)

输入半字：3C00 8000 7E01 BC00 → 打包：80003C00 BC007E01
末维的偶数项进入低半字，奇数项进入高半字。0x8000 是 FP16 的负零，0x7E01 是 NaN 位型。若误用数值转换、符号扩展或交换通道，近似数值比较可能漏检；本例没有浮点运算，应完整保留载荷与零符号。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
09.1
基础与递归	先做末维 2 的单次拆分，再对 rank 2/3、factor 2/4/8/32/64 做递归；同时覆盖常驻与循环布局。	检查两路形状、顺序、dtype 与还原后字节。末维不为 2 为单独的负例；不要直接将大于 2 的末维传入 split。
09.2
打包与拆包	int16、uint16、FP16、BF16 覆盖随机位型、±0、NaN、Inf 和尾块；另测低 0x8000、高 0x3C00。	第二组打包结果为 0x3C008000。按原索引还原，逐字节等于输入；用 FP32 作为非打包对照，保留失败的第一处 IR。
09.3
平台与入口	在 A2/A3 和 950 的默认模式运行社区 .to 写法；另测直接 tl.cast，并列出 uint32 左右移、按位或的有效范围。	给出目标 dtype、入口、TA/CANN、IR 和逐字节结果。分清 AST 限制、后端转换和设备差异，不以另一入口失败判定社区路径失败。
责任边界　Inductor 决定何时融合、拆分、打包及还原通道；TA 负责正确编译已发出的组合。只申请组合验证与明确支持范围，不将此项描述为缺少 tl.split 函数。

源码定位 · 12 处
PT 2.13 torch/_inductor/runtime/triton_helpers.py:922
PT 2.15 torch/_inductor/codegen/triton.py:6912
PT 2.16 torch/_inductor/codegen/triton.py:7245
PT 2.16 test/inductor/test_nested_reduction_lanes.py:94
TA python/triton/language/semantic.py:674
TA third_party/ascend/lib/TritonToLinalg/TritonOpConverter.cpp:2598
TA third_party/ascend/backend/dtype_guard.py:476
TA third_party/ascend/backend/op_dtype_config.py:341
TA third_party/ascend/backend/op_dtype_config.py:829
TA third_party/ascend/backend/op_dtype_config.py:1051
TA third_party/ascend/backend/op_dtype_config.py:1186
TA third_party/ascend/backend/op_dtype_config.py:1244
