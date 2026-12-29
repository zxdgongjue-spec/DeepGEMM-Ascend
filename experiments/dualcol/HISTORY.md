# 开发记录与证据索引

更新到 2026-12-29。时间标签来自实验日志文件名。每次追加写明相对哪个版本、使用多少卡及测量边界。以下数值不能跨行累加。没有完整源码的早期阶段以实验记录归档，未补造 Git 历史。

## 一、前置工作

| 阶段 | 改动及理由 | 结果与处置 |
|---|---|---|
| R10.7 | 让 W4A4 直接使用打包的 FP4 激活与权重，保留原始 Scale 指数，新增 C6 Host、JIT、对称缓冲和 Python 接口 | 作为 EP 参考，和旧 W4A8 路径分开 |
| PR28 DE | 提取 MegaMoE 编译拓扑，统一 Host、JIT、通信、调度、布局，两个逻辑域分别用 16/14 个 AIC | [初测](PR28.md) 中 Native28 相对 Native32 在 DT 上 A4、A8 Low Latency 慢 7.767%、7.250%。目标是兼容性，未验证 950PR |
| 预取试验 | 在 UB/L1B/L0B 已有 4/3/2 个缓冲时尝试 GMM1 前看两 Tile | 不减少请求字节。A4 到 A32 权重 76.5→612 MiB，MAC 9.954→79.553 μs，MTE1 13.709→109.277 μs。未凭 Cube Utilization 推断饱和。未合入未确认的预取或无效专家过滤 |
| DC1 | 评估拆分后独立 GEMM 的维度、分配与精度 | 曾因单卡内存不足中断，未用失败样本推算收益 |
| DC2-A1 | Intermediate 2048 拆为 8×256，保持量化组 32 边界，验证配对 Scale、激活及量化 | 144 组零差异 |
| DC2-B1/B2 | 真实专家权重，比较 Gate、Up、激活、FP4、Scale、GMM2、最终输出 | B1 的 M=2/3/4/16/24/32 六组零差异，B2 有 C6 通过标记 |
| DC3 | 两卡测试通信与计算重叠，区分单 Peer 和聚合载荷 | 双卡模拟不能替代真实 TP8。GMM1、GMM2 的重叠效果需分开度量 |

## 二、由微基准转向实际调用链

| 阶段 | 方法 | 结果与决策 |
|---|---|---|
| DC4-A4 | 在 EPLB 映射前捕获逻辑专家 ID，区分层与 Rank，排除 profile 行 | 保留 29 组路由。不能将逻辑路由直接解释成生产物理负载 |
| B0/B1/B2 | 保持真实 M 分布，单卡重放 EP 各 Rank 与切分 GMM | 29/29 计算代理胜出，合计降幅 17.188%。未计入完整融合 EP 的优势 |
| C0/C1 | 计算通信载荷，比较输入 BF16/FP4、输出 AG/A2A | 初版受 list API 和布局开销影响，废止用其估计 A2A 净收益的做法 |
| C1-R2 | 对齐 single tensor API 和拷贝边界 | 两卡 CHAIN_LIST 231.655→CHAIN_SINGLE 115.758 μs，single AG 与 A2A 链路仅差约 0.5 μs |
| C1-R3 | HCCL NPUGraph 捕获、变更输入并重放 | 两卡通信微基准 114.539→68.263 μs，不能视作完整层耗时 |
| C2/D1 | 核对真实权重加载、EP2 受控路由、Scale 恢复及输出重排 | CPU 验证 TP2、TP8 布局 |
| D2/D3 | 真实双卡完整链路对齐 Native，扩大到 29 组 | D2 三个场景两 Rank 输出差异为零，D3 后续校验记录为 58 项通过 |
| D4 | 同轮 EP/DC Eager 与 Graph | SEQ9 下 EP Graph 336.821，DC Graph 723.920 μs。三个场景 Graph 仍全部落后 |
| D5/D53 | 标记 EP、DC 和独立 PAIR，定位重复 SF 变换、Scatter 和两次 GEMM | [D53B 三场景](evidence/d53b.csv) SEQ9 中 DC PAIR 488.121 μs，已经超过 EP 全链 335.122 μs。等待事件和并行 Kernel 禁止直接相加 |

## 三、D6 Kernel 迭代

[阶段日志摘录](evidence/stages.log) 的方括号标记对应上传记录时间。没有明确数值的检查只作为正确性或设计证据。

| 阶段 | 修改与机制 | 验证结论 |
|---|---|---|
| A | 比对 Host/JIT 与运行头文件 | 46 个对应文件一致，定位普通 grouped GEMM 与 Native 融合 Kernel 的差异 |
| B1 · 030243 | 预排权重 Scale，消除重复变换，检查填充区 | PAIR 降低 3.083%，FULL 降低 3.626% |
| B2 · 031710 | 约束特定形状的零填充策略，仅消费有效行 | ABBA FULL 下降 14.47%，FULL_SF 下降 15.437%，依赖有效行协议 |
| B3 · 032639 | 试验 GMM2 Direct Store | 对无填充基线 FULL 回退 0.35%，FULL_SF 回退 0.199%，不将组合收益归于单个改动 |
| C1、C2-A | 对齐 Gate/Up 排布及 Scale 步长，建立融合前参考 | 作为 C2B 数值对照 |
| C2-B/C · 061520 | 复用 Native SIMD 的 SwiGLU、路由加权及 MXFP4 量化 | GMM1、FP4、Scale、最终输出逐项对齐。SIMD Event 下降 7.606%，该轮合计 11.027% |
| C3-A/B/C · 065504 | 拆出 GMM1/2 后审计 epilogue，配对 Gate/Up 物理槽位 | SEQ9 PAIR 368.140，DC 553.382 μs，确认计算以外仍有明显开销 |
| C3-D/E · 070619 | 校核配对 UB 地址，将 SIMD 放入 GMM1 尾处理 | 融合输出一致，尚未消除中间通信 |
| C3-F0/F1 · 071353 | 将有效行直接写成紧凑 Q 和 Scale，直接作为 HCCL 输入 | FP4、Scale、通信消费和最终结果通过 |
| C3-F2 · 071849 | 比较独立 SIMD 与紧凑写出 | Event 下降 3.009%，Wall 下降 2.907% |
| C3-G0/G1/G2 | 冻结、分阶段 trace、复查数据类型及 Scatter | SEQ9 Rank0 融合后 Scatter 活动约 72.2 μs。与其他流重叠，不能直接算作可省时间 |
| C3-G3 · 074713 | 两次 Scale Scatter 采用 int8 视图，保持 int16 存储语义 | 该轮 Event 下降 10.608%，Wall 下降 10.169% |
| G4-A/B1/B2 | TP2 转 TP8，GMM1 N 2048→512、GMM2 N 3072→768，重算 Compact 和元数据边界 | 29 组地址布局通过 |
| G4-B3 | 单物理卡加载 TP8 Rank0 分片，检查 FP4、Scale、保护区、GMM2 | 12 项通过。SEQ9 PAIR P50 109.623 μs，不含八卡通信 |
| G4-C/D · 084428 | 真八卡对比 Native EP8 与 DualCol TP8 | 29 组 Event 加速比 0.56114×，0 胜。失败结果保留 |
| G4-E/F | 同轮增加 PAIR，计算额外开销预算 | Event 仅余 3.621 μs，Wall 余 6.579 μs。详见 README |
| G4-G/G1/G2 | 对齐硬件时间窗口，尝试三路径采集 | 资源冲突、健康告警造成的退出不计入性能样本 |

## 四、G5 的决策与下一轮

| 阶段 | 设计与证据 | 决策 |
|---|---|---|
| A/B | 计算 512 条路由在 rank-major Compact 中的地址、前缀和 K Tile 偏移 | 依赖 TP8、T64、TopK8 固定边界 |
| C1/C2 | 将中间通信直接写入 a2，保留前缀区。D4 四次分片搬运，D2 两次批量 ND2NZ | CPU NZ 布局覆盖 29 组，两个候选均保留 |
| D1-A/R1 | 校验输入写入顺序，避免覆盖 Prefix。重命名与 Python select 冲突的脚本 | 60 项通过。导入失败不算 Kernel 失败 |
| D2 | 单卡同设备正反序对比 REF/D4/D2，分别计 PREP、GMM2、CHAIN | D2 为首选，D4 回退场景留作反例 |
| D3-A/B/R1 | 八卡 REF_A→OPT_A→OPT_B→REF_B，EP 为同时测量的漂移参考 | 首次在健康预检停止，等待 R1 完整结果。不得把单卡收益填入本栏 |

### 追加模板

每轮新建 evidence/日期-阶段/，保留旧文件。在本文件末尾追加一行并关联提交。提交前去除主机路径、进程清理脚本、模型、二进制、用户输入和凭据。

| 日期与阶段 | 基线及候选 SHA | 卡型/核数/软件版本 | 负载与时间窗口 | 正确性与失败数 | Event / Wall / 波动 | 证据路径 | 保留或回退 |
|---|---|---|---|---|---|---|---|
| 待追加 | | | | | | | |

### G6-A / B1 · 2026-12-29

以 d24fc18 为基线，新增 g6_combine.py、check_g6.py，修改 dualcol.py 和 run.sh。REF 默认双 Gather，候选在路由计划构建期合成物理行号。CPU 独立计数器与两条恢复路径一致，29 组共 14848 条路由。Python 编译、bash -n、历史 audit.py 通过。设备 A/B/A 与八卡 ABBA 待测，无新增 NPU 收益结论。

### G6-B1 R1 / G6-B2 · 2026-12-29

950DT 设备 6、CANN 9.3.0.P253，B1 R1 用户侧离线复测通过。29 组、14848 条路由、Eager 与 Graph A/B/A 差异均为零，退出码 0。组合索引源码 SHA256 为 414062b2c617340b6594b5471995c2d131c85621d9dfcade68d762bcfefd1a62。使用真实路由、合成 BF16 分片，未计时。

[B2 独立实验](b2/run_b2.sh) 使用 64 个 AIV 任务，每个任务按原 TopK 顺序读取 8 行 768 列，复用 Native vf_combine_reduce<false>，只输出 64×768 BF16。未接入默认 forward。激活冻结环境后执行 bash experiments/dualcol/b2/run_b2.sh "$SRC" 6，SRC 为带 deep-jit 子模块的 native32 源码目录。检查 29 组逐位一致和前后保护行，再对比 6 组 REF/SINGLE/NATIVE Graph 单次重放均摊耗时（μs）。SERIAL_DIFF 表示对照 CPU FP32 顺序累加的位差。设备编译和性能待验，未包含 AllToAll。

### G6-B2 R1 / R2 · 2026-12-29

72b93f2 的 Host、Import、JIT 与 29 组单卡合成 BF16 验证通过。设备脚本退出 0。外层汇总因 heredoc 错误退出 1。[六组日志摘录](evidence/g6_b2_r1.log) 用 python3 b2/report.py evidence/g6_b2_r1.log 复算。各场景 P50 等权均值 REF 20.1663、SINGLE 17.3303、NATIVE 15.0462 μs。对 REF 节省 5.1202 μs，6/6 胜。未测八卡全链。R2 提供 G6_COPIES=1/4/16，捕获同一输入的重复操作，每轮重放 50 次，按总调用数归一化，仅检查最后一次输出。每组使用独立目录。缓存复用和图调度也会影响差异，不能据此精确拆出 Kernel 时间。

### G6-B2 R2W / C1 · 2026-12-29

[同卡重放数据](evidence/g6_b2_r2w.csv) 来自 4cbc059、950DT 设备 6。每图 1/4/16 次时 REF 均摊 20.2825/14.6388/13.0517 μs，Native 15.1883/4.2503/3.3143 μs。各 29 组精度通过，六组计时均胜。重复使用输入会影响缓存，不能将 3.3143 视为独立调用延迟。停止单独调优 Combine，完整链收益待测。

[C1 输入实验](c1/run_c1.sh) 在本地模拟 AllGather 已完成的 64×3264 B 输入。64 个任务将各 Token 的 3072 B Q 和 192 B Scale 直接扇出到八个有效物理槽位。复用 B1 的原始路由到填充行映射。检查 Eager、Graph A/B/A、填充区及首尾保护行，六组比较每图 1 和 16 次。未含通信、路由权重、元数据、GMM1 Scale Transform。激活冻结环境后执行 bash experiments/dualcol/c1/run_c1.sh "$SRC" 6。CPU 映射与脚本静态检查通过，Host 编译及设备验证待执行。
