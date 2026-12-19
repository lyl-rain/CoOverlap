# CoOverlap 如何让动作使用更新的观测

2026-12-15 · AGX Orin · π0.5 · 主实验固定 180 ms

**研究问题**　在每个 Expert 作业必须按时完成的条件下，怎样选择 VLM 的分段、TPC 配额和归还边界，让实际执行的动作使用更新的视觉观测？在什么任务和运动速度下，这一改善足以提高成功率或减少动作停顿？

## 1. 先读哪些论文

| 论文 | 能借用的方法 | 需要在本项目重新处理的部分 |
|---|---|---|
| Lehoczky & Ramos-Thuel, [An Optimal Algorithm for Scheduling Soft-Aperiodic Tasks in Fixed-Priority Preemptive Systems](https://doi.org/10.1109/REAL.1992.242671)，RTSS 1992 | Slack stealing 的核心是算出可以提前让给后台任务、仍能保住前台截止时间的服务量。 | 经典单处理器抢占模型的最优性不能直接移植。这里 VLM 反复刷新，两个 GPU 任务能同时推进，已提交子块还会造成阻塞。 |
| Discepoli 等，[Compute Kernels as Moldable Tasks](https://antonio.paolillo.be/publications/workshops/ecrtsOspert2025_discepoli_moldablegpu_paper.pdf)，OSPERT 2025 | **先读第 V 节**。作者按 TPC 数标定执行时间，按截止时间选够用的 TPC，并指出独占标定遗漏并发访存与主机干扰。 | 对应现有模型的第一层。第二层必须估计两边分别减速多少，第三层处理一方提前完成以及能否赶上归还边界。 |
| Zhang & Ma，[Ripple](https://arxiv.org/abs/2611.01067)，2026 预印本 | 把前台 CPU 作业的时间余量换成 GPU 可消耗的访存字节预算，按层决定后台推理能否继续。 | 本项目 Expert 也在 GPU 上，给 VLM 多分 TPC 会同时减少 Expert 的计算资源并改变共享资源竞争。可直接用预测增加的 Expert 毫秒数做准入判断。 |
| Adamopoulos 等，[Robion](https://arxiv.org/pdf/2609.12075)，2026 预印本 | 在多机器人推理服务里限制 VLM 的 SM 占用，保护动作生成流。适合对照其分区策略。 | 已有工作研究 VLM 和动作流的 GPU 分区。这里应检验单板固定周期下，跨周期切分和边界归还能否比最好的固定分区更早交付可用观测。 |
| Yates 等，[Age of Information: An Introduction and Survey](https://user.eng.umd.edu/~ulukus/papers/journal/aoi-survey.pdf)，IEEE JSAC 2021；Günzel 等，[Maximum Reaction Time and Maximum Data Age](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ECRTS.2023.10)，ECRTS 2023 | 用源数据采样时间衡量信息年龄，追踪采样到输出的因果链。 | KV 已发布、Expert 已读取、动作已生效是三个时刻。用实际读取的版本计算每条动作的视觉观测年龄。首次使用延迟与全部动作年龄要分别统计。 |
| Wen 等，[VLALagBench](https://mast.stanford.edu/pubs/vlalagbench/paper.pdf)，2026 预印本 | **先读第 4.2 节**。考察任务、目标速度和执行方式对延迟敏感性的影响，区分观测过时与执行停顿。 | 这里主要改变视觉 KV 更新节奏。不能直接把整条推理管线的延迟曲线换算成 CoOverlap 的成功率。 |
| Li 等，[What Makes a VLA Reactive?](https://arxiv.org/abs/2611.15491)，CoRL 2026 Workshop | π0.5 动态操作实验表明，动作块之间的连续性有时比降低延迟更重要。 | 固定动作预测长度、实际执行长度与队列规则，另报动作块交界处的指令跳变和停顿。 |

进一步阅读可按缺口选择。要补 GPU 共执行干扰基线可看 [Orion，EuroSys 2024](https://fotstrt.github.io/files/2024-orion.pdf)。要做硬实时可调度性分析可看 [RTGPU](https://arxiv.org/abs/2101.10463)，先核对其 GPU 执行与隔离假设。要研究动作块衔接可看 [Real-Time Execution of Action Chunking Flow Policies，NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/file/300ccb2187dedd4edcc07f7e76d8e553-Paper-Conference.pdf)，首轮调度对照保持原动作生成算法不变。

## 2. 把现有三层模型用在调度决策上

第 \(i\) 个 Expert 作业在 \(r_i=iP\) 释放，输出就绪于 \(g_i\)，要求 \(R_{E,i}=g_i-r_i\le D_E=P=180\) ms。VLM 每次按序执行 SigLIP 和 18 层 PG。每个子块提交时选定配额，块内固定，符合 moldable 的描述。整次刷新若能在合法边界调整后续子块配额，则具有受限的 malleability。

对候选计划 \(a=(q,\text{子块序列},\text{归还规则})\)，可用以下分解检查可用余量。各项以毫秒计，时间区间互不重复。

\[
\underbrace{T_E^{solo}(8-q)-T_E^{solo}(8)}_{\text{让出 TPC 的代价}}
+\underbrace{\Delta_E^{overlap}(a)}_{\text{重叠干扰}}
+\underbrace{B_i(a)+H_i(a)+M_i}_{\text{跨周期阻塞、主机开销与保留余量}}
\le D_E-T_E^{solo}(8).
\]

这里假设 Expert 在本拍持续持有 \(8-q\) 个 TPC。令 \(\Delta_E^{overlap}=\hat T_E(a)-T_E^{solo}(8-q)\)，其中 \(\hat T_E\) 取分阶段模型的 Expert 设备执行时间。若 Expert 中途也能扩容，改用相同配额轨迹下的无干扰时间作参照。若直接使用端到端响应预测，已计入的等待和主机开销不再叠加。

1. 先筛掉可能拖慢本拍或下一拍 Expert 的方案。若回放仍等双方结束才能开始下一拍，继续检查联合墙钟时间。单独检查本拍 Expert 可能漏掉跨周期阻塞。
2. 在可行计划里，推算每个新版本能赶上的首次读取时刻，再结合该拍 Expert 耗时和动作队列估计实际使用年龄。例如两次发布分别在 653 和 680 ms，若都赶上 720 ms 的首次读取且后续相同，这 27 ms 不改变该次动作使用的观测。若发布推迟到 721 ms，就可能多等一拍。
3. 对归还边界附近的候选同时评估成功归还与错过归还。按[板端总结](./CoOverlap_技术总结_20261215_板端验证版.md)，Step 4 的 Light-23/tab 在 6+2 层、VLM 占 2 TPC 时判错归还，低估了 **联合时间** 27.01 ms。这个误差不能直接当成 Expert 超时量或固定安全余量。

硬截止时间是需求。依靠实测分位数、平均预测误差或长测零违约只能给出经验结果。要声称硬实时保证，还需给出适用运行条件、最坏执行时间、干扰及阻塞上界，并证明所有允许的计划均可调度。

## 3. 从刷新到动作，现有数据支持到哪一步

固定 180 ms、无额外干扰。下表来自[历史三窗口估算](/Users/moblumen/Desktop/CoOverlap2/results/20261211-route-page/e2e_pool.txt)，假设 VLM 结束即发布，下一拍才绑定新 KV。列值为各窗口中位数再取中位数，单位为 ms。

| 方案 | 快照固定到刷新完成 | 等待首次读取 | 首次使用它的 Expert 执行 | 快照固定到首批动作生成估算 |
|---|---:|---:|---:|---:|
| 优化串行，6 拍 | 1058.18 | 21.82 | 137.91 | 1217.91 |
| 固定 2/6，4 拍 | 652.90 | 67.10 | 172.99 | 892.99 |

刷新节省 405.28 ms。额外等待 45.28 ms，Expert 多用 35.08 ms，首批动作生成预计提前 324.92 ms。由此得到两个不同的降幅，分别为 38.3% 和 26.7%。

另用固定 2/6 的[刷新记录](/Users/moblumen/Desktop/CoOverlap2/results/20261212-lifecycle/lv-fixed-P180/refreshes_P180.csv)和[周期记录](/Users/moblumen/Desktop/CoOverlap2/results/20261212-lifecycle/lv-fixed-P180/periods_P180.csv)复核。取 ready_period 后一拍，核对 reader_version 与 build_version。500 次刷新中 499 次有后续读取，末次在回放结束时被截断。逐行相加 t_publish_ms、t_consume_ms 和首次读取那拍的 expert_ms，中位数为 **894.30 ms**。其中 t_consume_ms 是发布到首次启动的间隔，中位数为 68.01 ms。用 expert_response_ms 会重复计入唤醒等待，详见[回放代码](/Users/moblumen/Desktop/CoOverlap2/pi05/replay_run.py#L878)。

这一次复核只覆盖固定分区，使用回放输入和 GPU 事件。它支持首批动作生成时间的量级，尚未测量相机采样到动作生效的时间，也没有同批次闭环成功率数据。

## 4. 最小闭环实验

对每个视觉版本 \(v\) 记录相机采样 \(s_v\)、刷新释放、KV 发布 \(p_v\)。每拍记录 Expert 释放、读取版本和输出就绪。每条真正执行的动作 \(j\) 记录所属动作块、实际使用版本 \(v(j)\) 和执行时间 \(u_j\)。使用同一时钟或校准时钟差。若只能记录命令发出时刻，指标名称应注明该终点。

\[
A_j=u_j-s_{v(j)},\qquad F_v=\min_{j:v(j)=v}u_j-s_v .
\]

\(A_j\) 是逐动作的视觉观测年龄，包含重复使用旧 KV 的动作。\(F_v\) 是该帧首次影响执行的延迟，单独报告未被执行动作使用的版本比例，区分末尾截断。若 Expert 同时读取最新本体状态，另记本体状态时间戳。

| 对照 | 固定条件与唯一变化 | 能回答的问题 |
|---|---|---|
| A 优化串行 vs B 固定 2/6 | 同一 180 ms 周期、相同模型和完整刷新工作量，分别用已验证的 6 拍、4 拍切分 | 已有的系统加速能否让动作使用更新的视觉信息？ |
| B vs C 模型选出的完整计划 | 候选范围和负载一致，C 在独立测试前冻结 | 模型、动态配额和归还合起来能否超过强固定基线？若 C 与 B 相同，只能评价选型与校准成本。 |
| B vs B-delay | 保持 B 的计算和动作节奏，仿真中延迟开放新 KV，优先匹配 A 的读取年龄分布 | 当计算速度不变、视觉信息变旧时，动态任务的收益是否减弱？ |

第一轮可只做 A、B、B-delay。延迟组在仿真中用额外版本历史，给 B 同样的缓存条件，避免占满双缓冲反过来阻塞计算。先检查实际年龄分布、Expert 耗时、动作频率和停顿是否按设计变化。若无法匹配 A，报告实测年龄差，并把结果解释为延迟敏感性实验。

选择一组静止目标和一组同物体移动目标，后者分慢、快两档。推理期间仿真世界持续演进。固定模型权重、去噪步数、动作块长度、执行长度、控制频率和队列策略。按相同初始状态与随机种子配对，随机化方案顺序。

- **实时性**　分别列 Expert 和联合墙钟时间的违约数/总数、最坏值、p99 与积压情况。
- **新鲜度**　逐动作视觉年龄的中位数与 p95、首次生效延迟以及未使用版本比例。
- **任务表现**　按任务和速度列成功率、配对成功率差及 95% 置信区间，以回合为统计单位。另报抓取时位置误差、动作停顿时长和固定采样间隔下动作块边界的速度指令跳变量。平滑性改善不能单独证明控制稳定性。

最有说服力的结果是 B 达到截止时间要求，动作年龄比 A 低，动态任务表现更好，同时 B-delay 的收益随观测变旧而减弱。若只有年龄改善，论文应明确报告新鲜度收益和任务敏感性的边界。若只有刷新加快，先查首次读取和动作队列。
