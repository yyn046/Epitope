# LBEFuse 候选 03 源码核对记录

此目录是论文发布工作稿。下表记录从本地脚本中可追溯的入口和依赖。

| 环节 | 可追溯的入口或依赖 | 发布前需核对 |
| --- | --- | --- |
| 样本和坐标 | export_sequences.py 使用蛋白序列切片验证肽段，并核对蛋白哈希 | 该脚本是导出工具。以实际训练使用的划分清单为准，避免用导出工具重建另一套划分 |
| 提取表示 | run_external_bp3.py 调用 workflow.msa_worker、extract_esm.py 和 extract_openfold.py | 获取服务器版本并核对配置、模型权重来源、软件版本 |
| 模型训练 | candidate03_stage_eval.py 从 ceep_candidate03_ablation 导入训练入口和模型类，从原始运行 metrics.json 读取配置 | 保存实际划分、配置、检查点选择规则和分支标准化统计量 |
| 外部评估 | run_external_bp3.py 读取专用 FASTA，依赖大小写标签，按协议处理九残基窗口 | 将带标签评估与无标签新样本推理分为两个入口。用同一检查点验证两者对同一候选肽段的评分一致 |

## 已保留的实验记录

- results/comparison.csv：原候选 03 与分阶段特征分类器的比较。
- results/four_inputs.csv：四种输入设置的分类器比较。
- results/learning.csv：独立复跑的逐轮记录。损失列记录融合输出的二元交叉熵。

种子 42 的原始验证 AP 为 0.8488422830，Accuracy 为 0.8615853659，MCC 为 0.6893972661，AUROC 为 0.9093566894。复跑学习曲线应与原检查点指标分开报告。
