# OP_check
Triton-Ascend OP支持类型检查

需要 TA 回答什么
展开全部源码 打印 / 存为 PDF
以社区 Torch 的实际调用为起点，对照 TA 3.6.0。TorchNPU 尚未透传或已做回退，不代表 TA 已支持，也不能代替 TA 直测。

实现修复 · 3 项
010203
已有明确的构建或选项语义差异，请反馈修复方案与版本。

条件能力 · 2 项
0408
目标路径缺少能力，请反馈支持范围、实现计划或限制。

语义与组合验收 · 4 项
05060709
已有基础操作，请按输入和平台提供结果，不预判设备故障。

主题 / 版本	反馈类型	源码结论	请 TA 回复
01
Torch 扩展 · C++20
2.14–2.16
实现修复	Linux 版 ATen 从 2.14 起要求 C++20。TA 原生构建命令最后仍追加 C++17。	让含 ATen 的 Torch 启动器扩展原生使用 C++20，给出首个可用版本与冷编译日志。
02
noinline
2.16
实现修复	TA 接收 noinline=True 并写入 TTIR，但 Ascend 转换会告警并继续内联。	明确哪些模式能真正保留调用边界，提供转换前后 IR；未支持的模式请给出诊断与计划。
03
enable_fp_fusion
2.14–2.16
实现修复	TA 文档明确该字段仅用于兼容，不控制融合。已有显式 tl.fma 也不能替代开关。	让 False 禁止普通乘加隐式融合；区分显式 tl.fma，给出默认模式的 IR 与 FP32 位型。
04
ReductionOrdering.INNER_TREE
2.14 sum；2.15 起 prod
条件能力	TA 有普通归约，缺少指定块内归约树的枚举、参数和对应 IR 表达。	评估有序 sum / reduce 的支持方案，说明能保证的树、轴和块形状，以及不支持时的行为。
05
minimum / maximum
2.14–2.16
语义与组合验收	逐元素 tl.minimum / maximum 接受 propagate_nan；归约 tl.min / max 没有这个形参。	分别确认逐元素 ALL / NONE 和 tl.reduce 组合的 NaN、±0 结果，并说明裸 tl.min 的语义。
06
floor / ceil / trunc
2.16 helper 变更
语义与组合验收	TA 已有三项 FP32 映射。直接调用、转整数和返回浮点的 helper 有不同的结果要求。	逐个给出 floor、ceil、trunc 在目标架构上的映射与结果，特别区分原始 −0 与 helper 的 +0。
07
E8M0 缩放因子
2.14–2.16
语义与组合验收	社区用 uint8 承载 E8M0 缩放因子，再用位运算解码。原生 dtype 与这条等价路径要分别答复。	请底层分别说明原生 E8M0、uint8 承载及解码、FP32 / FP16 / BF16 / FP64 输出的支持范围。
08
bool atomic_or
2.15–2.16
条件能力	TA 能解析 relaxed，但原子类型检查拒绝 bool 和 8 位目标。普通 int32 路径不能证明支持。	评估布尔粒度的原子 OR 或等价安全实现，明确重复地址、掩码、相邻字节保护及不支持时的诊断。
09
tl.split
2.15 递归；2.16 打包
语义与组合验收	基础 split 有实现。需验证递归拆分与 uint16 位转换、uint32 移位和打包联用时能否逐位还原。	按 A2/A3、950 反馈 .to 实际表达式的编译及逐字节结果，单列直接 tl.cast 的限制。
点击主题跳转到示例与验收点。配套 Excel 的「验收与回填」按相同编号列出 27 个验收点。查看填写说明 ↓

基于指定工作区的 Git 提交和社区测试源码，未执行 NPU 设备测试。文中的输入、预期和验收条件不是实测结论。

实现修复
PyTorch 2.14–2.16
返回总览 

# 01Torch host extension 原生 C++20
Linux 版 ATen 从 2.14 起要求 C++20。TA 原生构建命令最后仍追加 C++17。

请 TA 回复
让含 ATen 的 Torch 启动器扩展原生使用 C++20，给出首个可用版本与冷编译日志。
社区改了什么
2.13 的 ATen.h 要求 C++17。#178150 将非 MSVC 的头文件检查提高到 202002L，已进入 v2.14.0；2.15/2.16 继续要求 C++20，#197417 还完善了 MSVC 判断。Linux 上的生效下界由头文件决定，不能从兼容层的版本注释推断为 2.15。

PR #178150 · bab118ec759
PR #197417 · 73053a9386e
TA 3.6.0 的实现与边界
TA 的 NPUUtils 构建 npu_utils.cpp。Torch 启动器设置 USE_TORCH_NPU 后会包含 ATen/ATen.h；builder 在 extra_cflags 和 CANN 参数之后又追加 -std=c++17。GCC/Clang 按最后一个标准选项生效。命中此组合时，头文件检查发生在设备 kernel 编译之前。

冷启动时的编译命令与检查条件 · 节选
c++ npu_utils.cpp -DUSE_TORCH_NPU … -std=c++20 … -std=c++17 -shared …

#if !defined(_MSC_VER) && __cplusplus < 202002L
#error C++20 or later compatible compiler is required to use ATen.
#endif
即便上层传入 C++20，命令尾部的 C++17 仍会覆盖它。父进程替换参数或预热 npu_utils.so 能绕开部分冷编译，但不能证明无预热的新进程可以独立构建。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
01.1
主进程冷构建	在 2.14、2.15、2.16 分别用独立空缓存和 kernel_launcher=torch 构建并加载 npu_utils.so；另测调用方先传 C++20。	完整 argv 的最终标准不低于 C++20，记录编译器、宏、头文件版本，三版均可构建和加载。
01.2
独立编译进程	关闭设备后端自动加载（TORCH_DEVICE_BACKEND_AUTOLOAD=0），禁用预热复用，独立可写缓存重试。再用只读缓存检查失败原因。	空缓存可独立成功；只读场景区分缓存写入错误与标准选择错误。不能以父进程已有 .so 作为通过依据。
01.3
兼容性对照	对照 2.13 和不包含 Torch/ATen 的扩展，检查标准选择及加载。	给出选择标准的规则和修复版本，不将所有非 Torch 扩展一律提升为 C++20。
责任边界　TA 负责自身 host extension 构建器；TorchNPU 的参数替换和预热仅是兼容手段。本项与 Inductor 的 cpp_wrapper 或 AOTI 代码生成无关。

源码定位 · 9 处
实现修复
PyTorch 2.16
返回总览 ↑

02 noinline：保留用户 JIT helper 的调用边界
TA 接收 noinline=True 并写入 TTIR，但 Ascend 转换会告警并继续内联。

请 TA 回复
明确哪些模式能真正保留调用边界，提供转换前后 IR；未支持的模式请给出诊断与计划。
社区改了什么
2.13–2.15 尚无本次 helper 装饰器保留逻辑。以 2.15 为例，Inductor 重建用户 Triton kernel 所依赖的 helper 时写普通 @triton.jit。2.16 的 #190885 读取 symbol.noinline，按原值重建装饰器，包含经别名引用的 helper。这里只讨论被调用函数，不是根 kernel 的启动选项。

PR #190885 · 439455d4582
TA 3.6.0 的实现与边界
JITFunction 和 code_generator 可把 noinline 写入 tt.func。TritonToLinalgPass 明确说明当前没有设备侧调用约定，发出 “noinline attribute is not honored; inlining the callee” 后内联。对应 MLIR 测试还检查转换后没有独立调用。属性存在与属性生效是两件事。

指针与标量参数 · 最小调用示意
@triton.jit(noinline=True)
def add_one(src, offset):
    return tl.load(src + offset) + 1.0

@triton.jit
def kernel(src, dst):
    offset = tl.program_id(0)
    tl.store(dst + offset, add_one(src, offset))
输入 3，内联和不内联均可能输出 4。只比数值会漏掉用户要求的调用边界，也无法说明后端是否保留独立函数。应比较同一 helper 的 TTIR 与转换后 IR。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
02.1
True 与默认值	对同一指针／标量 helper 分别设置 True、False 和省略选项；保留真实输入、写回和可观察调用。	True 路径在承诺支持的阶段保留独立函数及调用，提供后端 IR 或等价机器级证据。False / 省略允许内联，不强制必须内联。
02.2
依赖与别名	用直接调用和别名引用各跑一次；在相同环境先直编 TA，再检查 Inductor 重建源码。	重建代码和 TTIR 保留 True；TA 转换阶段不能把无条件内联标成已支持。回传各阶段产物和告警。
02.3
支持范围	列出默认模式、其他目标模式及标量／指针与 block 参数边界。	若后端无调用约定，请声明不支持的范围、可识别诊断和后续方案，不以参数解析成功代替支持。
责任边界　Inductor 负责重建正确的 helper 装饰器；TA 负责接收之后的函数调用语义。当前限制并不等同于数值错算，也不要求自动扩大 block 参数支持范围。

源码定位 · 7 处
实现修复
PyTorch 2.14–2.16
返回总览 


03enable_fp_fusion：控制隐式乘加融合
TA 文档明确该字段仅用于兼容，不控制融合。已有显式 tl.fma 也不能替代开关。

请 TA 回复
让 False 禁止普通乘加隐式融合；区分显式 tl.fma，给出默认模式的 IR 与 FP32 位型。
社区改了什么
2.13 已有该字段，2.14/2.15 继续把 not config.emulate_precision_casts 写入 triton_meta，再传到 triton.compile。2.16 的 #202218 增加显式配置，#204322 又让 deterministic 或 batch_invariant 强制关闭隐式收缩，并在特定 helper 中显式使用 tl.fma。并非 2.16 才首次传参。

PR #202218 · e6b1fb9c8c5
PR #204322 · 7e752fbd7bf
TA 3.6.0 的实现与边界
NPUOptions 可接收 enable_fp_fusion，但 TA 选项文档明确其值不影响浮点融合。另一个 disable_fma 走 pure-SIMT 分支，文档限定 950PR/950DT；不能据此推断默认模式支持通用选项。静态证据证明缺少控制保证，不代表每个表达式都会被融合。

FP32 区分用例 · 从内存加载，避免常量折叠
a = 1 + 2**-23;  b = 1 - 2**-23;  c = -1
ordinary = a * b + c
explicit = tl.fma(a, b, c)

FP32 分步舍入：round32(a * b) + c = 0
FP32 一次舍入：round32(a * b + c) = -2**-46
精确乘积是 1 − 2⁻⁴⁶。先舍入为 FP32 会得到 1，再减 1 得 0；融合乘加只舍入一次，保留 −2⁻⁴⁶。这个输入能区分两条路径，常见的容差比较反而可能把二者判成相同。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
03.1
普通乘加 · False	同一 FP32 kernel 设置 enable_fp_fusion=False，测试默认编译模式及不同块大小，单独记录实际 options。	普通 a*b+c 得 0。提供优化后 IR／指令和结果位型，证明没有隐式收缩；不能只展示 options 字典。
03.2
普通乘加 · True	使用 True 重编，排除缓存复用；与 False 对照编译产物。	允许收缩但不强制融合。给出控制生效的阶段和条件，不能要求所有 True 用例必须与 False 数值不同。
03.3
显式 tl.fma	两种设置下均计算显式 tl.fma，并将 pure-SIMT 与默认模式分开列出。	在声明支持 FP32 融合语义的路径，两种设置均应为 −2⁻⁴⁶。若不满足，分别说明显式 FMA 和隐式开关的限制。
责任边界　Inductor / TorchNPU 负责配置计算和透传；TA 负责消费实际收到的选项。应从 TA 直接编译开始验证，避免把上游漏传或未启用确定性模式混入后端结论。

源码定位 · 9 处
条件能力
PyTorch 2.14 sum；2.15 起 prod
返回总览 

04ReductionOrdering.INNER_TREE：严格归约顺序
TA 有普通归约，缺少指定块内归约树的枚举、参数和对应 IR 表达。

请 TA 回复
评估有序 sum / reduce 的支持方案，说明能保证的树、轴和块形状，以及不支持时的行为。
社区改了什么
2.13 为普通签名。2.14 的 #187971 为 strict sum 增加顺序参数；2.15 的 #192883 扩展至 strict prod，由 prod_inner_tree 转交 tl.reduce，2.16 延续。社区还要求 numerics=strict、单个明确轴、未显式指定 dtype、满足布局和 CUDA 等条件。这不是所有 NPU sum/prod 的前置依赖。

PR #187971 · 0768654cd28
PR #192883 · 932e78e9c9b
TA 3.6.0 的实现与边界
TA 3.6.0 的 tl.sum 和 tl.reduce 签名没有 reduction_ordering；TT_ReduceOp 未提供对应顺序属性。社区 has_triton_reduction_ordering() 只检查枚举成员，不编译验证。只增加枚举会让探测误报，不能保证转换和并行优化后仍按指定顺序合并。

社区 strict 调用形态 · 普通路径省略关键字
order = tl.constexpr(tl.ReductionOrdering.INNER_TREE)
total = tl.sum(values, axis, reduction_ordering=order)
product = tl.reduce(values, axis, _prod_accumulate, reduction_ordering=order)

FP32 示例：[1e20, 1, -1e20, 1]
相邻配对 → 0       先抵消大数再合并两个 1 → 2
两棵树都能每次稳定地产生相同结果，却彼此不同。示例只说明顺序会影响精度，不预设 0 或 2 就是社区要求的答案。验收必须固定分块方案和目标树，逐步按目标精度舍入。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
04.1
接口与表示	检查枚举、tl.sum、带 combine_fn 的 tl.reduce，另测无此参数的普通调用。	接口、IR 属性或等价显式运算序列能共同表达目标树；不支持的轴／类型有明确诊断，普通签名保持兼容。
04.2
加法、乘法顺序	固定 FP32 块并移动抵消项；乘法用 1±1/n 交替序列。对照相同树、逐步舍入的参考。	给出分块、合并顺序、转换后 IR 和逐位结果。不能只展示多次运行一致或 allclose。
04.3
适用条件	列出 dtype、归约轴、块大小、常驻／循环、尾块及跨块分阶段的保证范围。	明确块内与跨块各自的顺序保证。若暂不支持，给出可探测的能力边界，不静默退为普通归约。
责任边界　TA 负责块内归约顺序；Inductor / TorchNPU 负责 NPU 准入、目标 eager 参照、分块及回退。即便 TA 提供枚举，原生社区 CUDA 条件也不会自动选中 NPU。

源码定位 · 8 处
语义与组合验收
PyTorch 2.14–2.16
返回总览 

05minimum / maximum：NaN 传播与正负零
逐元素 tl.minimum / maximum 接受 propagate_nan；归约 tl.min / max 没有这个形参。

请 TA 回复
分别确认逐元素 ALL / NONE 和 tl.reduce 组合的 NaN、±0 结果，并说明裸 tl.min 的语义。
社区改了什么
2.13 的 minimum helper 使用 a < b、a != a 和 tl.where，maximum 同理。2.14 的 #190404 改用原生 tl.minimum / tl.maximum 并指定 PropagateNan.ALL，2.15/2.16 延续。归约通过 tl.reduce 调用带传播语义的 combine；严格零符号路径还显式处理相等值。社区没有把 propagate_nan 直接传给 tl.min。

PR #190404 · d9050c1fe8d
TA 3.6.0 的实现与边界
TA core.py 的逐元素接口默认 NONE，semantic.py 区分 ALL 对应 minimumf / maximumf 与 NONE 对应 minnumf / maxnumf。standard.py 的归约 tl.min / tl.max 没有 propagate_nan 形参，普通无索引 combine 调用默认的 core.minimum / maximum。两个入口既不能混用，也不能从前端 IR 名称推断最终设备的特殊值行为。

有 NaN 的两个输入 · 三种调用不可互换
tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)
tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)

@triton.jit
def nan_min(a, b):
    return tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)

tl.reduce(row, 0, nan_min)
tl.min(row, axis=0)
输入 (NaN, 3) 与 (3, NaN)，ALL 两种顺序都应得到 NaN；NONE 单侧 NaN 应选 3。再看 (+0, −0)：二者比较相等，普通相等断言无法发现符号翻转。社区 relaxed 归约示例要求 min 为 −0、max 为 +0；strict 的 combine 在 a == b 时选 b，需按相同顺序对照。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
05.1
逐元素传播	FP16、BF16、FP32 测 (NaN,3)、(3,NaN)、双 NaN、同值、正负无穷；分开运行 ALL、NONE、默认值。	ALL 任一 NaN 即 NaN；NONE 单侧返回数值，双 NaN 仍为 NaN。检查 isnan 和有限值，不将 NaN 载荷一致性擅自提升为要求。
05.2
逐元素零符号	对 (−0,+0)、(+0,−0)、同号零，分别执行 minimum / maximum 的 ALL 路径。	混合零按社区原生 minimum / maximum 语义检查 −0 / +0，并与同版本社区测试参考对照。用 signbit 或整数视图记录，保留两种输入顺序。
05.3
归约与接口边界	对 [1,−2,3,NaN] 和混合正负零行，分别运行 tl.reduce + ALL combine、严格相等选择及裸 tl.min / tl.max 对照。	ALL 组合传播 NaN；relaxed 混合零行 min 为 −0、max 为 +0；strict 按相等取右值的同序参考比较。单列裸归约的单侧 NaN 行为、限制及推荐写法。
责任边界　Inductor 选择逐元素接口与归约 combine；TA 负责这些操作在转换后的真实语义。若仅裸 tl.min 不支持该关键字，不等于社区要求新增这个签名。

源码定位 · 11 处
语义与组合验收
PyTorch 2.16 helper 变更
返回总览 

# 06CANN libdevice 映射与 FP32 取整 helper
TA 已有三项 FP32 映射。直接调用、转整数和返回浮点的 helper 有不同的结果要求。

请 TA 回复
逐个给出 floor、ceil、trunc 在目标架构上的映射与结果，特别区分原始 −0 与 helper 的 +0。
社区改了什么
以 2.15 为例，符号取整直接生成 libdevice.floor(x).to(index_dtype) 等表达式。2.16 的 #203406 改用 rounding_to_int：浮点才进 libdevice，整数直接转索引类型。trunc_to_float 对浮点截断结果再加正零，按 Python 物化语义归一化零符号。这不是新增三个数学函数，也不涉及四舍六入五成双。

PR #203406 · 7e3981f27d7
TA 3.6.0 的实现与边界
TA 的 get_module_map 将 triton.language.extra.libdevice 指向 extra.cann.libdevice。A2/A3 与 950 的相应架构前缀下，FP32 分支映射到 __hmf_floor_fp32、__hmf_ceil_fp32 和 __hmf_trunc_fp32。其他分支可走 builder 的 floor、ceil 或按符号选择二者。须按实际芯片与编译模式记录采用哪条路径。

FP32 参考值 · 依次为向下、向上、向零取整
输入 x          floor(x)    ceil(x)    trunc(x)
   -1.5            -2          -1          -1
   +1.5            +1          +2          +1
   -0.5            -1          -0          -0
   +0.5            +0          +1          +0
   -0.0            -0          -0          -0

trunc_to_float(-0.5) = libdevice.trunc(-0.5) + (+0.0) → +0.0
直接 trunc(−0.5) 的参考是 −0，而社区 trunc_to_float 有意得到 +0。两层都要采样。若只检查最后转成整数的 0，就看不出符号差异。对动态索引，floor(−1.5) 与 trunc(−1.5) 相差 1，会改变地址或掩码。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
06.1
三项基础函数	逐函数输入表内数值、±0、整数邻域、次正规数、±Inf 和 NaN。区分运行时标量与张量。	逐项对照同版本社区 FP32 参考。零看符号，无穷看符号及类别，NaN 看类别；附映射符号及 IR，声明次正规数处理策略。
06.2
两个 helper	分别运行 rounding_to_int 的三种模式与 trunc_to_float；用整数 16777217 做旁路对照。	可表示的有限输入转索引值正确；整数 16777217 不得经 FP32 变成 16777216。浮点 helper 的负小数截断为 +0。NaN、Inf 不作整数转换断言。
06.3
动态 shape 与尾块	用小于、等于、大于块长的运行时长度，保存有效位置、尾块 mask 和输出；对比默认模式下的实际 CANN 路径。	结果和有效范围与参考一致，掩码外哨兵不变。按架构反馈三项各自支持域，不能用常量折叠后的结果代替设备实现。
责任边界　TA 负责模块映射、FP32 基础运算及其组合的编译行为；Inductor 负责 helper 分支、整数旁路与加正零。不把 TA 3.6.0 的映射结论外推到旧版本。

源码定位 · 10 处
语义与组合验收
PyTorch 2.14–2.16
返回总览 

TA 负责`__hmf_*` 映射与基础运算（已满足）；`trunc_to_float` 的 −0 问题属于 TA 侧`addf` 行为，需 TA 回复；整数旁路需 Inductor 把`is_floating(x)` 改为`x.dtype.is_floating()` ；post2 默认路径的 −0 丢失仅影响 950 + post2 组合，post3 起已消除
映射（FP32 floor/ceil/trunc）

- post3 及之后（含 post4）：按架构分派到`__hmf_floor/ceil/trunc_fp32` （`hivm.custom:*_fp32` ），A2/A3/950 一致。
- post2：仅 950 且设`TRITON_ENABLE_LIBDEVICE_SIMT=1` 才走`__hmf_*` ；默认走 builder 路径（`math.floor/ceil` ，trunc 为`where(x≥0, floor, ceil)` ）。
2. 基础函数（06.1）

- `__hmf_*` 路径（A2/A3 真机、950 post3、950 post2 SIMT）： 支持 。表内值、±0、整数邻域、次正规数（不冲洗）、±Inf 与社区 FP32 参考逐位一致；NaN 统一规范为 +qNaN(0x7FFFFF)，需在声明中注明。
- 950 + post2 默认路径：floor(−0.0)、ceil/trunc 的 5 个 −0 用例返回 +0，其余正确。post3 起该路径已不存在。
3. Inductor helper（06.2）

- `rounding_to_int` 浮点输入：三模式 × int32/int64 全部正确（`.to(int)` 为饱和转换：NaN→0，±Inf→∓INT_MAX/MIN，仅记录）。
- `trunc_to_float` ：在`__hmf_*` 路径下`trunc(−0.5) + (+0.0)` 仍为 −0.0 ，+0 归一化失效（950/A2 均复现）。 请 TA 确认`arith.addf(-0.0, 0.0)` 的 lowering/硬件加法行为。
- 整数旁路：PR #203406 原文`if is_floating(x):` 在 TA 上编译失败（Triton 前端把`@jit` 函数的 bool 返回值物化为张量，两支都被追踪，`libdevice.floor(int32)` 被 guard 拒绝）。改为`if x.dtype.is_floating():` 后全部通过，16777217 不经 FP32。 请 Inductor 侧修改条件写法。
4. 动态 shape 与尾块（06.3） ：n</=/>BLOCK × 三模式，pos/valid/输出/掩码外哨兵全部正确（950、A2 真机）。


# 07E8M0 整数解码与目标类型转换
社区用 uint8 承载 E8M0 缩放因子，再用位运算解码。原生 dtype 与这条等价路径要分别答复。

请 TA 回复
请底层分别说明原生 E8M0、uint8 承载及解码、FP32 / FP16 / BF16 / FP64 输出的支持范围。
社区改了什么
E8M0 是 8 位纯指数格式，常用于 MX 分组量化的共享 scale。编码 0–254 表示 2 的（编码减 127）次幂，255 表示 NaN。2.13 允许 view、搬运和部分专用算子，未放开这类通用转换。2.14 的 #190593 新增专门 lowering，2.15/2.16 延续。这里只讨论 E8M0 转浮点，不含反向编码。

PR #190593 · ae1e9b16ecc
TA 3.6.0 的实现与边界
社区可将 E8M0 参数按 u8 / tl.uint8 承载。TA 的 dot_scaled 文档提到以 uint8 表示 E8M0 scale，只说明特定矩阵乘法的输入协议，不能证明有独立的通用 E8M0 dtype、加载存储和转换。请分别评估原生表示及通用整数序列；不预设必须增加专用指令或 libdevice.ldexp。

从缩放字节到真实数值 · 等价计算示意
raw = [0, 1, 126, 127, 128, 129, 254, 255]       # uint8
fp32 = [2⁻¹²⁷, 2⁻¹²⁶, 0.5, 1, 2, 4, 2¹²⁷, NaN]

bits = raw_u8.to(tl.int32) << 23
bits = tl.where(raw_u8 == 0,   0x00400000, bits)
bits = tl.where(raw_u8 == 255, 0x7F800001, bits)
scale = bits.to(tl.float32, bitcast=True)
result = scale.to(target_dtype)
编码 128 对应 2.0，量化值 3 的反量化结果是 6，不是 384。FP32 的指数偏置也为 127，尾数占 23 位，因此普通编码只需左移。若不单独处理 0 和 255，会错成 +0 与 +Inf。FP16 输出范围更窄，转出 0 或 Inf 不必然是解码错误。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
07.1
原生类型与承载	分别检查 torch.float8_e8m0fnu 张量直接入参、uint8.view(torch.float8_e8m0fnu) 后转换，以及 TA 直接用 uint8 指针加载原始字节。	逐层说明原生 dtype、签名、存储／加载、通用 cast 与专用 scale 消费支持。若只能以 uint8 承载，请明确 ABI、布局及可用写法。
07.2
FP32 位型	先测示例 8 个编码，再枚举全部 256 个字节。分开存回 bitcast 后的 FP32 与后续运算结果。	编码 0 在 bitcast 处为 0x00400000，127 为 0x3F800000，128 为 0x40000000，255 目标位型 0x7F800001。记录次正规数冲零、NaN 静默化发生阶段。
07.3
目标转换	FP32、FP16、BF16、FP64 分列，对照同版 eager 或社区 CPU 参考；补充乘以 3 的端到端 scale 示例。	按目标格式检查舍入、下溢、溢出及 NaN 类别。若某 SoC 不支持 FP64 等目标，给出明确边界和诊断；不能据此否定其他目标。
责任边界　Inductor 定义解码算法并生成特殊值处理；TA 评估数据类型、存储和通用运算能否执行。框架的 dtype 准入与回退单列。社区 CPU/CUDA 用例不是 NPU 已通过的证据。

源码定位 · 10 处
条件能力
PyTorch 2.15–2.16

返回总览 

# 08atomic_or：relaxed 布尔累积写入
TA 能解析 relaxed，但原子类型检查拒绝 bool 和 8 位目标。普通 int32 路径不能证明支持。

请 TA 回复
评估布尔粒度的原子 OR 或等价安全实现，明确重复地址、掩码、相邻字节保护及不支持时的诊断。
社区改了什么
2.13/2.14 在 atomic_add 存储分支尚未按 bool 选择 OR。2.15 的 #193584 按目标 dtype 分流：布尔累积写入生成 tl.atomic_or，其他类型仍用 tl.atomic_add；2.16 延续。确切用例为 index_put(accumulate=True)，不是所有 scatter 或普通布尔赋值都会进入这条路径。

PR #193584 · 005f87e078f
TA 3.6.0 的实现与边界
TA 的 atomic_or 先做 atom_red_typechecking_impl，再解析 sem 和 scope。它接受 relaxed 这一内存序，但元素宽度低于 16 位会被拒绝；A2/A3 和 a5 的配置还明确将 bool、int8、uint8 列为不支持。逻辑 bool 对应 i1，即使底层按字节存储，也不能直接替换成 32 位指针。

社区回归输入与生成形态 · 重复索引和已有 True
x      = [False, True]
idx    = [0, 0, 1]
values = [True, True, True]
x.index_put((idx,), values, accumulate=True) → [True, True]

tl.atomic_or(out_ptr + offsets, values, mask, sem='relaxed')
索引 0 被两个 True 同时写入，索引 1 原本已是 True。布尔累积是 OR，重复写不能翻转。relaxed 放宽的是内存排序，不允许丢失原子性；将 bool 指针直接解释为 i32 还可能越过边界或改动邻居。

验收用例与回填要求
验收点	输入与方法	预期与所需证据
08.1
类型与内存序分离	在同一模式分别以 int32、bool 目标提交 sem=relaxed；区分前端拒绝、后端编译和实际执行。	保留生成代码、指针元素类型和编译日志。int32 成功只能作为对照；请给出 bool 可用的版本或明确拒绝信息。
08.2
并发、重复索引	跨多个 program 重复写同一位置；覆盖全 False、真假混合、已有 True + False 和示例输入，重复执行。	每个目标等于初值与全部有效写入值的 OR；不丢 True，不出现偶发翻转。单独记录是否真的走原子路径。
08.3
存储粒度与尾块	用非对齐起点、奇数长度、相邻 bool 竞争和尾块 mask，前后放置可辨认的保护字节。	所有掩码外及相邻非目标字节不变；若采用宽字原子模拟，说明对齐、边界、并发安全及分配前提。
责任边界　TA 负责原子实现和能力声明；Inductor / TorchNPU 负责在支持范围外选择安全回退。上层回退只能证明该用例未进入 TA，不能作为原生 bool 原子通过的证据。

源码定位 · 8 处
语义与组合验收
PyTorch 2.15 递归；2.16 打包
返回总览 

# 09 tl.split：递归拆分与 16 位打包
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

## 8. 回复结论（按平台反馈 `.to` 表达式，单列 `tl.cast` 限制）

### 8.1 社区 `.to` 实际表达式：编译与逐字节结果

验证对象为 Inductor 2.13–2.16 实际发射的组合：`x.to(tl.uint16, bitcast=True)` → `tl.split`/`tl.reshape`/`tl.permute` → `low.to(tl.uint32) | (high.to(tl.uint32) << 16)` → 递归 `tl.split` → `part.to(tl.uint16).to(dtype, bitcast=True)` / `(part >> 16).to(tl.uint16).to(dtype, bitcast=True)`。TA 适配层 IR：位转换为 `arith.bitcast`，`.to(tl.uint32)` 为 `arith.extui`，`<<`/`|`/`>>` 为 `arith.shli`/`ori`/`shrui`，`.to(tl.uint16)` 为 `arith.trunci`，`tt.split` 为 stride 2 的 `tensor.extract_slice`；post2 与 main-dev 一致。

| 平台 | 环境 | 编译 | 逐字节结果 |
|---|---|---|---|
| 950 | Ascend950PR_9579，TA 3.6.0.post2，CANN 9.2.0，torch_npu 2.10.0.post7 | 360 个 kernel 全部编译通过 | **377/377 一致**：2.13 helper、2.15 递归拆分、2.16 打包与非打包路径，rank 2/3，factor 2/4/8/32/64，循环/常驻布局，有无尾块，int16/uint16/fp16/bf16/fp32；定值 `3C00 8000 7E01 BC00 \| 8000 3C00` → `0x80003C00 0xBC007E01 0x3C008000` 命中 |
| A2 | Ascend910B4，TA 3.6.0.post4，CANN 9.2.5，torch_npu 2.10.0.post7 | 360 个 kernel 全部编译通过，无编译错误 | **247/377 一致，130 不一致**。一致：2.13 helper 15/15、2.15 递归拆分 180/180、2.16 非打包 fp32 36/36、factor=2 16/16。不一致：2.16 打包路径 int16/uint16/fp16/bf16 × factor 4/8/32/64 × 两种布局 × rank 2/3 × 尾块 128/128，加定值检查 2 例 |
| A3 | Ascend910_9391，无真机 | 编译期（`triton.compile` 指定 arch）：post2 160/160 通过，main-dev `.to` 128/128 通过 | 待真机运行 `split_pack_verify_a3.py` |

A2 不一致的根因：打包步骤 `low.to(tl.uint32)` 的零扩展（`arith.extui`）在 A2 上表现为符号扩展，`low` bit15 置位时打包字高 16 位被填成 1，还原后高半字为 `0xFFFF`；TA 侧 IR 正确，缺陷在 A2 lowering（bishengir）。影响 PyTorch 2.16 Inductor 在 A2 上所有 factor>2 且 dtype 为 16 位的 nested-reduction 拆分。候选临时绕过：`(v.to(tl.int32) & 0xFFFF)` 代替 `v.to(tl.uint32)`，待 A2 上 `split_pack_isolate_a2.py` 的 K0/K0c/W0 确认。

### 8.2 直接 `tl.cast` 的限制（单列）

- 限制发生在 **AST 入口层的 dtype guard**，按函数名 `triton.language.cast` 匹配；`x.to()` 解析为 `tensor.to`，没有对应规则，**不经过 guard**。Inductor 发射的是 `.to`，社区路径不受此限制影响。
- TA 3.6.0.post2 未启用 `cast` 规则：950 上直接 `tl.cast` 182/182 通过，A2/A3 编译期 160/160 通过。
- post3 及之后（含 A2 验证所用的 post4、main-dev）：A2/A3 的 `cast` unsupported 列表含 uint16/uint32/uint64，直接 `tl.cast(x, tl.uint16)` 被拒绝，报错为 `operator 'cast' does not support dtype 'uint16' (operand #2); supported dtypes on Atlas A2 products/Atlas A3 products: uint8, int8, int16, int32, int64, float16, float32, bfloat16, bool`；A5 只限制 fp64，950 不受影响。A2 上 130 例 `tl.cast` 用例全部是此拒绝，不含 cast 的 52 例通过。
- 这是入口层的限制，不是后端转换或设备失败：A2/A3 编译期对同一组合的 `.to` 形态全部通过；`lshift`/`rshift`/`or` 规则的黑名单只有浮点类型，uint32 移位与按位或不受限；`supported` 列表缺少 uint16/uint32 不构成拒绝，也不能据此推断设备失败。直接 `tl.cast` 写法在 A2/A3 需改为 `.to()` 或先转到支持的 dtype。

### 8.3 按验收点的结论

1. **09.1 基础与递归拆分**：`tl.split` 要求末维为 2，返回两路并去掉该维，与上游一致。2.13 helper、2.15 递归拆分、两种布局、rank 2/3、factor 2–64、尾块在 A2 与 950 上逐字节一致；末维非 2 在前端 `semantic.split` 被拒绝。A2/950 可回复"支持"，A3 待真机。
2. **09.2 打包与拆包**：950 可回复"支持"（含 ±0、NaN、Inf、尾块逐字节一致）。A2 不能回复"支持"：2.16 打包路径存在 `extui` 缺陷，需 TA/CANN 修复；修复前 PyTorch 2.16 在 A2 上的 16 位 nested-reduction 拆分结果不可信。
3. **09.3 平台与入口**：`.to` 在 A2/A3/950 编译全部通过；直接 `tl.cast` 到无符号目标在 A2/A3 被 guard 拒绝属预期行为。建议在支持表文档中补齐 uint32 左右移、按位或的实际有效范围（950 实测可用；A2 编译通过，运行正确性取决于 09.2 修复）。

### 8.4 待办

A3 真机运行 `split_pack_verify_a3.py`；A2 运行 `split_pack_isolate_a2.py --dump-ir` 确认 `extui` 缺陷与绕过；torch 2.16 Inductor 端到端（`test_nested_reduction_lanes.py`）在 A2/950 上复测；缺陷单附 A2 结果、规律与 IR。


源码定位 · 12 处
回填说明与源码基线
返回总览 ↑
支持或部分支持：按验收点填写 TA 版本 / commit、CANN、SoC、编译模式和适用输入。附实际命令、IR、结果位型或可复现的测试记录。平台不同请分行。
不支持或不适用：指出限制发生在前端、转换、编译器还是设备，给出可识别的诊断、建议的上层回退方式、负责人和计划版本。不适用需写明原因。
验证顺序：先直接运行 TA 侧最小用例，再对照 Inductor 生成代码和实际选路。两层证据分开，不以缓存命中、参数能解析或走 fallback 的结果证明原生支持。
PyTorch v2.13.0 cf30153c4c1（对照） · v2.14.0 2b3ec348290 · v2.15.0 31a77fc9c0a · v2.16.0 27e20e8715c

Triton-Ascend 3.6.0 @ 204e11ff7716 · TorchNPU @ 6ccdadac0482（仅作集成参考）

基于指定工作区的 Git 提交和社区测试源码，未执行 NPU 设备测试。文中的输入、预期和验收条件不是实测结论。 代码块为源码节选或等价示意，不是完整设备测试脚本。PT 为社区 PyTorch，TA 为 Triton-Ascend，PTA 为 TorchNPU；引用行号对应所列版本。
