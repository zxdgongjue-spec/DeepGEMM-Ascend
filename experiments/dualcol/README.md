# DualCol TP8 与 Native MegaMoE EP8

**2026-12-29 · 研究分支 · 尚未达到替换 Native 的条件。** 设备侧 G4-F 实测可用计算余量仅 3.621 μs。G5-D2 在单卡局部链路平均节省 7.521 μs。两组数据来自不同实验，不能直接相加。G5 八卡 ABBA 尚无通过记录。

[核心代码](dualcol.py) · [GMM1 尾处理](epilogue.hpp) · [GMM2 D2](fp8_gemm.hpp) · [D4 对照](fp8_gemm_d4.hpp) · [PR28 审查](PR28.md) · [历史数据](evidence/) · [复算入口](audit.py) · [追加记录](HISTORY.md)

## 1. 哪些版本可以对比

| Git 版本 | 代码范围 | 审计要点 |
|---|---|---|
| fd5d22d | Ascend main 分叉点 | 原始接口和通用 GEMM |
| [965fcbe](https://github.com/zxdgongjue-spec/DeepGEMM-Ascend/commit/965fcbed5308562aaf7a6479ef9bd205a1f2845f) | Native W4A4 C6、PR28、编译目标补丁 | 默认 32 核，保留原仓库 TileLang 导出 |
| [87c0cfd](https://github.com/zxdgongjue-spec/DeepGEMM-Ascend/commit/87c0cfdd66d51c0a8acbbc22f240848852fbcb81) | G4-F REF | GMM1 融合，GMM2 使用常规连续输入 |
| [6834553](https://github.com/zxdgongjue-spec/DeepGEMM-Ascend/commit/6834553ab69cdee2663b0a8782636fb6c6df97f1) | G5 D2 与 D4 | [直接查看 G4 → G5 改动](https://github.com/zxdgongjue-spec/DeepGEMM-Ascend/compare/87c0cfdd66d51c0a8acbbc22f240848852fbcb81...6834553ab69cdee2663b0a8782636fb6c6df97f1) |

历史工作目录没有完整 Git 历史。本分支按可核验的快照提交。部分文件从分卷源码、带行号的源码输出及差异恢复后逐字节比对。中间实验仅有日志的，见 HISTORY。新编写的复测脚本与历史测试脚本分开说明。

## 2. 从全局到单个 Tile

配置为 950DT、CANN 9.3.0.P253、Python 3.12.13、Torch 2.13.0+cpu、torch_npu 2.13.0.post1。服务环境快照为 vLLM 0.34.0+empty、vllm-ascend 0.34.0rc2.dev60+g366e3ea11。模型为 GLM-5.3 W4A4C8 MXFP4 20L，读取第 3 层专家权重。以下数据来自算子重放，未在 0.30rc2 + CANN 9.2.1 回归。

### 全局放置

EP8 每卡持有 32 个完整专家。DualCol 每卡持有 256 个专家各自的 1/8 输出列。每卡常驻权重均为 612 MiB。每个专家对应 19.125 MiB，拆分后每卡每专家 2.390625 MiB。常驻容量、逻辑请求量及实际 HBM 流量应分开看。

以 SEQ9 为例，全局 101 个活跃专家，最繁忙 EP Rank 有 17 个。假设每个活跃专家读一次，EP 最重卡请求 325.125 MiB，DualCol 每卡约 241.45 MiB。全局权重总量未变，削减的是最重卡的请求量。分片增加了本地分组数，降低单组输出宽度，并引入中间集合通信。权重比值不能作为时间加速比。

### Token 与路由

64 个有效位置，每卡 8 个，每位置选 8 个专家，产生 512 条路由。SEQ 是采样编号。序列长度、请求 Batch、有效位置数和专家数各有不同含义。路由来自减层测试记录，复测用固定路由、合成激活与路由概率。不能据此声称覆盖 512K 上下文或 B32 生产分布。

1. 输入 AllGather 将 8×3264 字节的本卡输入扩展为 64 行。每行 3072 字节 FP4 和 192 字节 Scale。
2. 以专家 ID 组织 512 条路由。每组预留 256 行，真实 M 在本组路由中不超过 38，当前 Compact 协议要求 M≤64。有效行索引与前缀分别描述填充布局和紧凑布局。分配的行数不代表有效计算量。
3. GMM1 在每卡计算 Gate 和 Up 各 256 列，逻辑 N=512、K=6144。pack 将每对 128 列组织在同一计算 Tile，权重 Scale 转换为需要的步长。
4. Epilogue 通过物理槽位配对，读取路由权重并融合 SwiGLU、MXFP4 量化及紧凑写出。每个 Rank 写 65536 字节 FP4 加 4096 字节 Scale。中间 AllGather 拼成 557056 字节。
5. GMM2 每卡负责 768 个输出列，K=2048。每卡需要完整的中间激活。G5 在 L1 装入时按来源 Rank 取数据，仍然独立整理 Scale。
6. 恢复每个位置的 8 条输出，FP32 求和再转 BF16。AllToAll 回到原始 Token 所在 Rank，转置还原 8×6144。通信、合并和输出布局都应纳入完整 MoE 时间。

### G5 Compact ABI

| 区间，左闭右开，单位字节 | 含义 |
|---|---|
| GMM1 每组 [0,65536) | 最多 64 行有效 BF16 |
| [131072,131328)、[133120,133128) | 路由权重、元数据 |
| 首组 [163840,229376)、[229376,233472) | 所有有效路由的本卡 Q 与 Scale |
| GMM2 a2 [0,557056) | 8 个 69632 字节通信分片 |
| a2 [557056,558080) | 256 个 int32 前缀 |

D2 的 K Tile 宽 512，取两个来源 Rank，每个 Rank 的两段 64 字节按批次送入 NZ。D4 使用四次分片搬运。保持 GEMM2 的 Scale 处理和权重布局不变。Prefix 以有效路由行为单位。清空整个 a2、将普通连续激活送入该形状或与 REF 混用 JIT 都会破坏协议。实验头文件仅替换隔离副本，通用包保留默认 GEMM 行为。

## 3. 逐文件清单

| 文件或目录 | 改动和检查方法 |
|---|---|
| csrc/apis/mega_moe.hpp | 原生 FP4 Host 入口、校验、工作区、编译拓扑查询 |
| csrc/jit_kernels/mega_moe*.hpp | 通用和 C6 的发射块数、核数断言、缓存名一致性 |
| deep_gemm/mega 与 deep_gemm/__init__.py | 导出 fp4_fp4_mega_moe、Native FP4 权重变换、对称缓冲 |
| deep_gemm/include/deep_gemm 下 mega_moe_topology.hpp、layout、scheduler、comm | 核数、分域、任务与工作区一致性，逐项见 PR28.md |
| 同目录 mega_moe.hpp、mega_moe_w4a4_c6.hpp、simd/mega_moe.hpp | Native 计算、搬运及量化参考路径 |
| 实验目录 activation.py、weight_pair.py | FP4 量化、Scale 成对打包及类型检查 |
| dualcol.py | 分片加载、路由规划、工作区复用、三次通信和输出恢复 |
| epilogue.hpp | 融合 GMM1 输出处理，参考和优化共用 |
| fp8_gemm.hpp、fp8_gemm_d4.hpp | 实验性 GMM2 装入路径，D4 仅留作对照 |
| routes.json | 29 组 seq、hist256、original_ids，移除未使用的 variants，文件哈希与原始整包不同 |
| bench8.py、run.sh、compare.py | 新增复测工具，依据原始初始化、权重加载与采样流程整理，未在 NPU 重跑 |

## 4. 性能判定

G4-F 对每条路由使用关键 Rank 的统计量，再等权汇总。单位 μs。PAIR 用准备好的输入连续执行两次 grouped GEMM，包含对应尾处理及接口成本，不代表硬件 MAC 时间。DC−PAIR 也包括数据整理、同步和流水变化，不能全部归为 HCCL。

| 口径 | EP | PAIR | DC | EP−PAIR | DC−PAIR | PAIR 胜场 | EP/DC |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Event](evidence/g4f_event.csv) |126.053|122.432|225.788|3.621|103.355|19/29|0.5583×|
| [Wall](evidence/g4f_wall.csv) |155.494|148.915|253.435|6.579|104.520|22/29|0.6135×|

Event 完整链平均落后 99.735 μs。若 PAIR 不变，追平需要减少约 96.5% 的额外开销。若目标为 1.1×，总预算仅 114.594 μs，已比 PAIR 少约 7.84 μs。即使所有非 PAIR 操作完全隐藏，仍需压缩计算路径。这个推断依赖 PAIR 不变的假设。独立测量不能证明融合后无法进一步压缩。

G5 单卡模拟 TP8 Rank 0，只测 Compact 已收到至 GMM2 输出。四组汇总取各场景合并采样的 P50。正反轮次分别取 P50 再求平均不能精确还原合并分位数。

| SEQ | 活跃专家 | REF | D4 | D2 | D2 相对 REF 降幅 |
|---|---:|---:|---:|---:|---:|
|16|80|56.303|57.009|50.434|10.42%|
|19|93|58.222|56.375|50.573|13.14%|
|9|101|58.169|55.973|49.620|14.70%|
|5|135|70.055|71.040|62.037|11.45%|

[60 项检查](evidence/g5_d1.log) 覆盖 REF、D4、D2 各四组的 Eager A/B、Graph A/B/A。REF Eager 建立参考值。两候选版本在有效输出上逐位一致，未观察到 Compact 或 Prefix 破坏。不能外推到未测形状。

[分轮测量](evidence/g5_d2.log) 与 [汇总](evidence/g5_summary.log) 显示 D2 两轮共 8/8 胜出，局部链路降幅 12.393%，平均节省 7.521 μs。D4 合并后 2/4 胜出，平均节省 0.588 μs。D2 独立 GMM2 慢约 1.314 μs，独立 PREP 省约 4.322 μs。二者之差比 CHAIN 实测节省少约 4.513 μs。不同 Graph 边界造成的差额尚未归因，不能计作已证实的流水收益。

## 5. 审计和复测

从仓库根目录执行。离线审计只依赖 Python 标准库。运行八卡前应使用具备独占资源的健康节点，并按仓库构建流程从本分支编译 Native32。勿使用缺失 REF 提交的浅克隆。

```bash
python3 experiments/dualcol/audit.py
git diff 87c0cfd 6834553 -- experiments/dualcol
git apply --check experiments/dualcol/native28.patch
# 以下参数为编译完成且含 _C*.so 与 include 的 deep_gemm 包目录，以及模型目录
bash experiments/dualcol/run.sh "$DG_PACKAGE" "$MODEL"
```

脚本不清理其他进程。每次生成独立目录，REF_A、OPT_A、OPT_B、REF_B 使用独立进程和 JIT 缓存。每轮检查 29 组输入，按 A/B/A 改变数值，分别校验 Native 与 DC、PAIR 与 DC 中间结果。每个样本包含 10 次 replay，去掉前 6 轮后保留 30 轮。先按轮取八卡最大值，再取中位数。comparison.csv 包含两轮收益、EP 漂移和 PAIR。比较完整链路时同时报告原始增益和基准漂移。新的复测脚本不等价于原服务器脚本逐字节副本。

28 核另建工作树，执行 git apply experiments/dualcol/native28.patch 后重新编译并清空该目标的独立 JIT 缓存。补丁联动私有拓扑和两份 JIT 文件。确认 Host 与设备 SMS 一致。bench8.py 固定 Native32，不能直接用来证明 28 核 TP8 可用。28 核兼容验证和新分支的真机重编译验收应分别记录。

## G6-A / B1 输出恢复实验

G4-G1 的 SEQ24 / 27 八卡 Trace 中，GMM2 结束至下轮 GMM1 开始分别为 75.141 / 82.617 μs。窗口同时覆盖输出和下轮输入。两条路由的 Gather 分类总计为 11.062 / 11.094 μs，不能直接算作输出优化收益。SEQ24 Rank 0 的一个周期在 GMM2 后连续出现约 3.75 和 2.75 μs 的 Gather，随后是 Cast、Reduce、输出交换与布局恢复。B1 只替换两次 Gather。输入仍保留 AllGather、路由展开、Q/SF Scatter 和路由权重整理。

每条原始路由 j 的输出来自 y2[valid[inverse[j]]]。初始化固定路由计划时组合两个索引，执行期直接读取 512×768 个 BF16。省去一个 768 KiB 临时张量及其一次写出、一次读取，实际 HBM 流量待测。TopK 顺序、FP32 归约、BF16 转换和 AllToAll 不变。动态路由变化时须重建映射，固定计划计时未含这笔成本。

在已激活的 CANN 9.3 环境和仓库根目录执行。单卡检查仅需 Torch 和 torch_npu，请分配空闲健康卡。八卡入口要求已独占 8 卡，沿用上文的包和模型路径。

```bash
python3 experiments/dualcol/check_g6.py
ASCEND_RT_VISIBLE_DEVICES=6 python3 -u experiments/dualcol/check_g6.py --npu
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash experiments/dualcol/run.sh "$DG_PACKAGE" "$MODEL" g6
```

默认 run.sh 仍比较 G4 与 G5。传入 g6 后各组都使用 G5-D2，REF_A 和 REF_B 使用双 Gather，OPT_A 和 OPT_B 使用单 Gather，详见每组 variant.log。先检查单卡合成 BF16 的有效行和求和输出逐位一致、NaN 填充区无泄漏、Graph A/B/A，再检查八卡真实权重完整输出。比较 comparison.csv 的 save_a、save_b、ep_drift 和 Wall。两个方向均胜且超过漂移和复测波动后再评估默认启用。

## G8 通信优化与验收记录（2026-12-31）

**当前决策：保留 G7-D7D 的 HCCL 默认路径。B1 Direct 已通过双向复测，作为 B2 实验基线。**

环境为 Ascend 950DT 八卡、CANN 9.3.0.P253、HCCL AIV、HCCL_BUFFSIZE=400。测试放行了 3、5 卡的 Warning。下列时间单位均为 μs。结果目录均位于 PR28 工作区的 results 下。

### A4-D1 / D2 独立通信

[D1](g8/a4d1.py) 以 64 个 AIV 分别处理 8 个目标 Rank 的 8 个分片。16 次单操作图 replay 下，三项 Event 中位数之和从 65.694 降到 50.453。单次 replay 下从 149.914 升到 151.264。ACK 只确认看到 READY。

[D2](g8/a4d2.py) 固定每样本 32 次通信，图深度为 1、4、16、32，分别 replay 32、8、2、1 次。每次取八卡最大值，再取 20 个有效样本的中位数。深度 32 的 Event 结果如下。

| 路径 | HCCL | Direct | 节省 | 配对胜次 |
|---|---:|---:|---:|---:|
| Input AG | 13.868 | 7.718 | 6.150 | 20/20 |
| Mid AG | 15.447 | 8.468 | 6.980 | 18/20 |
| Output A2A | 8.355 | 6.962 | 1.393 | 19/20 |

Direct 三项合计由深度 1 的 49.566 降至深度 16 的 23.560 和深度 32 的 23.148。图深度影响明显。深度 32 节省 14.523 是独立测试之和，不能直接从 MoE 延迟中扣除。结果目录为 DC4-G8-A4-D1.pNF8p9qJ 和 DC4-G8-A4-D2.UsbUDMIR。

### A4-D3 消费后确认

[D3](g8/a4d3.py)（9da8ff8）使用两个槽。写第 N 轮前等待同槽第 N−2 轮 ACK，远端写完发布 READY，接收端完成本地快照 DMA 后发布 ACK。每轮更换输入，连续 replay 32 次。DC4-G8-A4-D3.yDXOtHfF 通过 8 × 3 × 32 = 768 次历史校验，共 221,249,536 字节。49,152 次 READY 和等量 ACK 是按协议推算的数量。该试验未引入真实 GMM 消费者。

### B1 输入通信集成（未通过）

[B1](g8/b1_input_tp8.py)（15be682）依次运行 HCCL 和 Direct。仅替换 opt2 输入 AllGather。每卡发送 26,112 字节，接收 208,896 字节。独立扩展加载通信核，从对称槽复制到原 input_recv 后 ACK，Dispatch 继续读取本地副本。复制成本纳入计时。保留 GMM、Mid AG、Combine 和输出 A2A。

DC4-G8-B1.nThUZbgV 中 HCCL 通过 29 条路由。Event 下 EP8 125.379，TP8 142.921，落后 17.542。Wall 下 EP8 155.576，TP8 172.985，落后 17.409。TP8 两项均为 0/29 胜。Direct 在首条路由 SEQ 3 的八个 PLAN_READY 后报告 local_rank 0 进程 215978 退出 −9（SIGKILL），无首条 EXACT，无 Direct 性能结果。需核对 09:38:09 附近的主机、容器内存和调度日志，不能从退出码确定 OOM 或设备故障。

复测要求两组均通过 29 条路由、八卡 epoch 一致、计算核一致。报告两组 EP 漂移、Direct 相对 HCCL 的 Event/Wall 节省及相对 EP8 差距。收益接近漂移时执行 ABBA。未通过前不切换默认路径。

### 后续记录约定

每次代码变更同步记录动机、基线、文件与数据流变化、正确性约束、复现入口和验收条件。设备结果回传后追加版本、目录、测试环境、计时口径、失败记录、性能差值与保留或回退决定。待验证项与实测结果分开记录。

### G8-B1-R0 离线排障

[诊断脚本](g8/b1_r0.py) 仅针对 DC4-G8-B1.nThUZbgV，运行方式为 python3 -I b1_r0.py "$B1"。不修改原目录，不初始化 NPU。先查完整 controller.log，再对照实际生成的 d5_rank.py、b1_input.py、每卡 JIT 缓存和 epoch 文件，最后核对 2026-12-31 09:38:09 附近的内核日志。按主机时间和 PID 命名空间复核。当前 cgroup 计数为累计值，不能单独归因。缓存命中不证明执行成功。

验收标记 G8_B1_R0_COLLECTION_PASS 仅表示采集流程结束。无内核日志权限或无匹配时保留原因未定。下一轮只在证据支持后调整资源配置，否则在扩展加载、prepare、SymmBuffer、图捕获及首次回放前后加逐 Rank 标记。当前只有模拟缺失日志工具的本地自测通过，现场结果待补。

### B1-R0 现场结果与 B1-R1 诊断

DC4-G8-B1-R0.ocydxi5J 采集成功。215978 至 215985 全部 SIGKILL，首条 Direct EXACT 未完成。八份 Direct 缓存均有 kernel.o 和 .committed。采集时 memory.failcnt 和 oom_kill 均为 0，dmesg 无匹配，journal 无文件。不能确定信号来源或证明已执行设备核。

[R1](g8/b1_r1.py) 从失败目录隔离复制 DIRECT/run，重建缓存，保留输入核、DualCol 及 Combine，跳过其余路由和性能循环。每卡 stage 日志记录扩展、JIT、对称缓冲区、预热、捕获、回放及释放。通过条件为八进程正常退出、SEQ 3 原有精度检查通过、64 个 lane 计数一致且八卡同轮、全部 RELEASE_DONE。单路通过后仍需全量复测。已用模拟源文件验证生成和语法，真机待测。

### B1-R1W2 资源等待

DC4-G8-B1-R1W.4Y02ydLD 在第一次八卡就绪后，第二次检查发现卡 5 新增 8F19A03F，未启动 TP8。卡 1、3 当时均报 81AF8009。此前的 SIGKILL 尚未复现或定位。

[wait_b1w2.py](g8/wait_b1w2.py) 沿用 R1W 的临时放行集合，未知 Warning 记录详情并清零连续就绪次数，Critical 等异常状态停止。最多 360 次，仅连续两次八卡满足原内存和进程条件后启动。模拟验证已知码、未知码、Critical 分支通过。现场仍按 R1 的 SEQ 3、八卡 epoch 和释放标记验收。告警放行不代表设备健康结论。

### B1-R1W2 现场结果与 B1-R2 全量复测

DC4-G8-B1-R1W2.7zzHDoUZ 退出 0。SEQ 3 八卡均 EXACT_DONE、EPOCH 9、RELEASE_DONE。6 次预热加 3 次正确性回放与计数一致。本轮未复现 SIGKILL，无法归因，也未计时。

[R2](g8/b1_r2.py) 复用 B1 生成器、D5 计时和 W2 资源检查。按 HCCL、Direct 顺序各跑 29 条路由，恢复 40 轮各 10 次回放。每卡每条 Direct 路由应达到 409，检查 232 条记录。核对计算核、EP 漂移、Event 与 Wall 差值。结果见下，原 HCCL 默认路径不变。

### B1-R2 全量结果与 R3 反向验证

d2b0c88，DC4-G8-B1-R2.05F7q3oN。HCCL、Direct 各 29 条 EXACT，232 个 epoch 记录均为 409，计算核检查通过。每个指标按路由等权平均，单位 μs。

| 指标 | HCCL → Direct | 节省 | 同组 EP8 前 → 后 | 与 EP8 差距缩小 | Direct 胜 EP8 |
|---|---|---:|---|---:|---:|
| Event | 143.065 → 131.961 | 11.104 | 125.416 → 123.175 | 8.863 | 4/29 |
| Wall | 170.163 → 159.923 | 10.240 | 152.524 → 151.434 | 9.150 | 3/29 |

两项均 29/29 胜原 TP8。差距缩小量是两组 TP8−EP8 的差值，无法完全消除环境影响。Event 仍落后 8.786，达到 1.10× 还需节省 19.984。保留 Input Direct 候选，暂不切换默认实现。

[R3](g8/b1_r3.py) 复用 R2 脚本，只倒转为 Direct 后 HCCL，再恢复报告列顺序。核对相同路径源码，输出 paired.csv。AB、BA 均正且两轮平均差距缩小才支持继续集成。两轮间隔可能带来环境变化，不能等同于连续 ABBA。设备结果待补。

### B1-R3 反向验收与 B2 Mid Direct

400b06c，DC4-G8-B1-R3.bCnyxYOa。两组 EXACT、每卡每路由 409 轮、跨批源码一致性均通过。以下为 R2 AB 和 R3 BA 两批结果（μs）。

| 指标 | AB 节省 | BA 节省 | 平均节省 | 相对 EP 差距缩小 | 仍落后 EP | 两向都胜 HCCL |
|---|---:|---:|---:|---:|---:|---:|
| Event | 11.104 | 11.083 | 11.094 | 8.966 | 8.696 | 29/29 |
| Wall | 10.240 | 7.813 | 9.027 | 9.069 | 8.351 | 29/29 |

Event 两方向接近，Wall 波动较大。按路由取两批差值均值后两指标各胜 EP8 4/29。保留 B1 为实验对照，尚未达到整体超越目标。

[B2](g8/b2_mid.py) 从 R3 DIRECT/run 读取冻结实现。B1 的输入走 Direct，中间走 HCCL。B2 仅在 opt2 把中间汇聚改成相同 input.asc 的 mode 1。每卡 69632 字节，8 卡共 557056 字节。第二张指针表指向原 g5_mid_recv，接收复制后 ACK。相同计数器按次递增，奇数 Input 用槽 0，偶数 Mid 用槽 1。同槽隔两次调用复用。保留 GMM、Direct SF、输出 A2A 和 EP8。仍为串行分阶段，尚未实现计算重叠。

按 B1、B2 顺序运行，分别要求八卡 29 路由 EXACT、409 和 818 轮。报告 SAVE 和 GAP_DROP，正值代表改善，GAP 为 B2 减同组 EP8。首轮结果见下，收益需反向验证。

### B2 八卡首轮结果与反向复测

7afdb7b，DC4-G8-B2.LYvHxGQZ。两组各 29 条路由 EXACT，8 卡每条分别 409/818 轮，GMM 与通信核一致。每行按 29 条路由等权平均，单位 μs。

| 指标 | B1 → B2 | 节省 | EP1 → EP2 | B2 − EP2 | 达 1.10× 还需节省 |
|---|---|---:|---|---:|---:|
| Event | 131.490 → 124.516 | 6.974 | 122.878 → 124.553 | −0.036 | 11.287 |
| Wall | 160.205 → 153.514 | 6.691 | 151.553 → 153.451 | +0.063 | 14.013 |

两项均 29/29 胜 B1、13/29 胜同组 EP8。差值按未舍入数据统计。EP8 分别变慢 1.675、1.898，超过平均胜负差。Direct Mid 有收益，整体与 EP8 接近，尚无稳定领先证据。SEQ 4 落后 14.016/15.215，优先对照 13、7、23、25 和已胜出的 16、26。

[反向复测](g8/b2_reverse.py) 复用首轮脚本先 B2 后 B1，恢复列顺序后核对四个运行目录对应源码并按路由配对。SAVE 为 B1−B2，GAP 为 B2−EP2，NEED110 为 B2−EP2/1.1。两批非连续，保留 EP 漂移。后续重点测量中间通信可与 GMM 重叠的时间，当前仍为串行。反向结果见下。

### B2-R1 双向结果及 G8-C1

9b952aa，DC4-G8-B2-R1.Gd4Y8DuX。反向两组精度、源码和 409/818 轮检查通过。两批按 29 条路由等权，单位 μs。

| 指标 | AB / BA 节省 | 平均节省 | B2 / EP8 | B2 胜 EP8 | 达 1.10× 还需节省 |
|---|---|---:|---|---:|---:|
| Event | 6.974 / 10.687 | 8.830 | 123.912 / 123.979 | 13/29 | 11.204 |
| Wall | 6.691 / 13.310 | 10.000 | 151.914 / 152.085 | 14/29 | 13.655 |

B2 两方向两指标均 29/29 胜 B1，冻结为实验基线。相对 EP8 平均接近持平，不能认定稳定领先。SEQ 13 和 28 的 B2 只差 0.781，而 EP8 差 17.002，需同时分析 EP 负载和 TP 关键路径。

[C1](g8/c1_profile.py) 复用 B2-R1 的 B2/run，按 D6B 方法采集 4、5、7、13、19、23、25、26、28。每卡每路由 6+3+3+10 次 opt2，每次两次通信，期望 44。检查输出、72 份 kernel_details 和 576 个完整周期。MID 为 G1 结束到 G2 开始，TAIL_HEAD 为 G2 结束到下一 G1 开始。两者包含多项开销，不能直接算作可隐藏时间。与无插桩 Event 偏差超过 5% 标 REVIEW。模拟生成通过，真机待测。
