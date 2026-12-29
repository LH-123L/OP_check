⼀、分析结论
Issue #4120 实际涉及两个问题，建议拆开处理。
问题 判断 责任模块
开启 TaskQueue 后，Kernel 与 
Event 执⾏乱序
尚未证实，存在其他更值得怀疑的原因 Triton Runtime / 
torch_npu / vLLM
关闭 TaskQueue 后，图捕获失败 确认存在代码缺陷 Triton-Ascend Launcher
我已经针对第⼆个问题制作了修复补丁，同时针对第⼀个问题提供了定位实验和回归测试。
issue4120.zip
⼆、问题背景
客户使⽤ Ascend 950DT、CANN 9.3.0-beta.2、Triton-Ascend 3.6.0.post2，在 vLLM Model 
Runner V2 异步调度和图模式下，出现⻓⽂本推理结果异常，甚⾄跨请求内容污染。
原始实验数据如下。
实验条件 异常率
正常运⾏ 14%–16%
Kernel 执⾏前全局同步 20%
Kernel 执⾏后全局同步 1%
Kernel 执⾏后 Stream 同步 4%
Kernel 执⾏后 CPU 等待 20ms 4%
整个 Step 结束后同步 18%
UVA Buffer 深度从 2 增⾄ 3 2%
这⾥最值得关注的是最后⼀项。
仅增加 UVA Buffer 的轮转深度，异常率就从约 15% 降到了 2%。这意味着需要重点排查 Host 
Buffer 的⽣命周期。
三、开启 TaskQueue 是否真的会导致乱序？
1. Issue 提交者的推测
Host线程 TaskQueue线程 NPU Stream
提交Triton写Kernel
Record Event
下发写Kernel
Event可能早于Kernel
如果 Event 确实绕过 TaskQueue 直接下发，这个推测是成⽴的。
2. 实际源码存在不同情况
我检查了本地 Triton-Ascend 和 torch_npu 源码。
操作 源码调⽤路径
Triton Kernel triton_async_launch → OpCommand.Run()
Event.record NPUEvent::record → LaunchRecordEventTask
Stream.wait_event NPUEvent::block → LaunchWaitEventTask
torch_npu 在启⽤任务队列且使⽤普通异步流的情况下，Event 的记录和等待也会进⼊任务队列。
正常预期如下。
Triton Kernel Launch Event.record Stream.wait_event
torch_npu TaskQueue
下发写Kernel
记录Event
其他Stream等待Event
执⾏读Kernel
因此，Host 异步返回本身不⾜以证明 Stream 语义遭到破坏。
⽽且 Issue 作者⾃⼰构造的独⽴测试，连续运⾏ 200～300 次均未复现乱序。
仍需进⼀步检查实际部署版本的多队列、跨流以及图回放路径。
四、我更怀疑的原因——UVA Buffer 提前复⽤
vLLM 的 FusedStagedWriter 使⽤多个 UvaBufferPool 保存待写⼊数据，包括 indices、starts、
contents 等。
默认轮转深度为 2，源码明确要求调⽤⽅在复⽤ Buffer 前确保设备已经完成读取。
原始源码 buffer_utils.py
可能出现以下竞争。
CPU UVA Buffer TaskQueue NPU
Step 1 写⼊Buffer A
提交Kernel 1
Step 2 写⼊Buffer B
提交Kernel 2
Step 3 覆盖Buffer A
执⾏Kernel 1
读取Buffer A
可能读到Step 3的数据
这种情况下，即使所有 Kernel 严格遵循 Stream 顺序，也会出现错误结果。
这可以解释为什么以下三种⼿段均有效。
• 增加 Buffer 深度，延⻓复⽤周期。
• CPU sleep，给设备更多消费数据的时间。
• Kernel 后同步，确保设备读取完成。
建议优先验证这个假设。我在压缩包中提供了 uva_probe.py，通过每个 Buffer 槽位的完成事件，在
下次 CPU 覆盖前进⾏等待，避免每个 Kernel 都强制同步。
该⽅案⽬前⽤于定位，尚未确认是最终根因。
五、确认的 Triton Bug 及修复
关闭 TaskQueue 后，Launcher 存在如下逻辑。
auto ret = execute(*call);
if (ret == CANN_SUCCESS)
 ret = cann_synchronize_stream(call->stream);
图捕获期间禁⽌执⾏ Stream 同步，因此会触发 EE1016。
修复⽅案
在同步之前查询当前 Stream 的捕获状态。
static inline cann_error cann_synchronize_stream(
 cann_stream stream) {
 aclmdlRICaptureStatus status =
 ACL_MODEL_RI_CAPTURE_STATUS_NONE;
 aclmdlRI model = nullptr;
 auto ret = aclmdlRICaptureGetInfo(
 stream, &status, &model);
 if (ret != ACL_SUCCESS)
 return ret;
 if (status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE)
 return ACL_SUCCESS;
 return aclrtSynchronizeStream(stream);
}
场景 修复后⾏为
TaskQueue 开启 保持原有⾏为
TaskQueue 关闭，普通执⾏ 保留 Stream 同步
TaskQueue 关闭，图捕获中 跳过 Stream 同步
捕获状态查询失败 返回错误
另外，我在较新的本地 Triton-Ascend 源码快照中已经发现了类似的 cann_stream_is_capturing() 
保护逻辑，建议优先核实是否已有社区修复可以回合到客户版本。
六、修复交付及验证情况
issue4120.zip
⽂件 ⽤途
triton-capture.patch 图捕获修复补丁
probe_4120.py Event、wait_stream、图回放测试
uva_probe.py UVA ⽣命周期定位实验
check_mock.py C++ 同步逻辑模拟测试
check_slots.py Buffer 轮转模拟测试
README.md 使⽤⽅法及验证步骤
已完成补丁应⽤检查、C++ 模拟测试、Buffer 轮转测试和 Python 语法检查，均通过。
验证限制：当前环境没有昇腾硬件，补丁基于本地 96cd1c3 源码，客户使⽤的 3.6.0.post2 
Launcher 代码结构不同，需要回移。尚未完成真机验证，也未提交社区 PR。
七、建议处理优先级
优先级 任务 责任⽅
P0 排查 UVA Buffer 提前复⽤及跨请求污染 vLLM-Ascend
P0 修复 TaskQueue 关闭时图捕获失败 Triton-Ascend
P0 验证 Kernel 与 Event 的实际⼊队、出队顺序 torch_npu
P1 建⽴异步下发、跨流、图回放组合回归测试 Triton-Ascend
从 Triton 编译器团队的⻆度，我建议先接下图捕获 Bug，同时联合 torch_npu、vLLM 团队定位主
问题。暂时不要通过给所有 Triton Kernel 增加强制同步来解决，否则会破坏异步执⾏能⼒，带来系
统性性能损失。
