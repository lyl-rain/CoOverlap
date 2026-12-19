# CoOverlap

面向嵌入式 GPU 的分块视觉语言动作（VLA）模型实时调度。当前版本基于 NVIDIA Jetson AGX Orin 64 GB 和 π0.5，研究如何在周期性动作生成满足时限的条件下，通过 VLM 分块、TPC 资源分区与在线调度缩短新观测的有效生效时间。

本仓库记录 2026 年 12 月 9–18 日的实现、评测和技术总结。

## 系统实现

- **执行器**：将 SigLIP 与 PaliGemma 的 18 层推理拆为连续子块，与每周期 10 步 Expert 作业串行或分区共执行，并使用双缓冲管理 KV 版本。
- **GPU 分区**：CUDA Graph、TPC/SM 掩码、实际 SM 覆盖见证、两侧完成事件和运行时资源选择；支持 VLM 1–7 TPC 配额。
- **性能预测与计划编译**：按工作量、资源配额和干扰条件建立耗时模型，生成满足 Expert 与联合响应时限的计划。
- **在线调度**：根据剩余时间、当前构建进度与可行工作量，在后续路径、配额、串行与暂停之间做决策。
- **实验评测**：周期响应、刷新发布、首次使用新 KV 的动作生成、观测年龄、违约、积压及版本正确性。

## 阶段结果

| 实验 | 结果 |
| --- | --- |
| 180 ms 无额外干扰，优化串行与固定 2/6 分区 | 完整刷新由 6 拍减至 4 拍，VLM 就绪时间估计由 1058 ms 降至 653 ms（−38.3%） |
| L3 突发扰动，Full-Q2 与 Full | 五拍内零违约完成率 40.0% → 52.2%，首次使用新 KV 的 Expert 完成时间均值提前 60.95 ms |
| L2 随机扰动，Full-Q2 与 Full | 6 个正式窗共 11,875 个计费周期，两种时限均无超期；五拍内完成率合计 82/750 → 89/750 |
| 全配额离线规划 | 150–220 ms 的 701 个预算点中 485 点存在预测可行路径；对比最优单一配额，293 点预测可以更早发布 KV |
| 全配额板端功能验收 | 两个冒烟窗口通过：每窗覆盖 266 个 VLM 分区图、14 个 Expert 作业图；逐位数值一致、KV 版本错配 0 |

表中包含板端回放、离线预测与功能验收三个实验口径，分别以各批次原始统计为准。功能冒烟仅验证执行器正确性，正式性能对照仍需扩样。时间记录截至 Expert 生成完成，实际机器人执行链路仍需验证。

## 目录

| 路径 | 内容 |
| --- | --- |
| [`pi05/`](pi05/) | VLA 执行器、分块、资源掩码、模型辅助调度、在线策略、评测统计 |
| [`probe/`](probe/) | CUDA/SM 见证与同步工具源代码 |
| [`tools/`](tools/) | 编译、计划生成、板端回放与实验入口 |
| [`tests/`](tests/) | 离线回归、策略、模拟 GPU 和验收测试 |
| [`results/`](results/) | 12 月 9–18 日各批次的分析脚本、汇总 CSV、预测表、配置和图表 |
| [`offline-review-20261216/`](offline-review-20261216/) | 离线复算、隔离修改补丁、模拟回归脚本、补测方案及汇总表 |
| [`docs/`](docs/) | 技术总结、性能模型、文献笔记、汇报及后续计划 |
| [`third_party/`](third_party/) | OpenPI 源代码快照与版本记录 |
| [`third_party-patches/`](third_party-patches/) | libsmctrl 在 Jetson CUDA 13.2 上的兼容性补丁 |

### 关键实验与报告

- [技术总结（板端验证版）](docs/CoOverlap_技术总结_20261215_板端验证版.md)
- [性能预测与自动规划（Step 5.3）](results/20261215-step53-model-planner/README.md)
- [静态资源计划与板端回放（Step 6.1）](results/20261216-step61-static-plans/)
- [在线调度实验（Step 6.2）](results/20261217-step62-r2/)
- [突发扰动实验及复核（Step 6.5.2）](results/20261218-l3-review/README.md)
- [随机扰动实验及复核（Step 6.5.3）](results/20261218-l2-review/README.md)
- [观测年龄分析](results/20261218-age-diagnosis/README.md)
- [全配额规划与调度对照（Step 7.2）](results/20261218-step72-schedulers/summary.txt)
- [全配额板端功能验收（Step 7.3）](results/20261218-step73-acceptance/)
- [下一阶段实验计划](results/20261218-scheduler-plan/plan.md)

## 离线复现

以下命令在项目根目录执行。规划和模拟测试不需要访问板端：

```bash
python3 -B tools/pi05_full_tpc.py --period-ms 180 --out /tmp/cooverlap-plan
python3 -B tests/test_schedulers.py
python3 -B tests/test_step73_acc.py
```

板端环境需提供 Jetson AGX Orin、与实验相符的 CUDA/PyTorch、libsmctrl 源码和 π0.5 checkpoint/tokenizer。实验入口见 `tools/build.sh`、`tools/pi05_replay.sh`，模型资产由运行环境提供。FlashRT 基线依赖其上游项目；OpenPI 快照保留其许可证及提交版本。

公开版本集中保留实现源码、测试、实验汇总、预测表和技术资料。原始逐周期记录、历史运行日志、设备连接信息及完整冻结环境位于本地实验档案。历史分析脚本需要原归档的逐条记录时，应将输入数据恢复到对应目录。机器相关绝对路径需按本地安装位置调整。
