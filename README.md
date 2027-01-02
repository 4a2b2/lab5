# 实验五：多模态情感分析（Multimodal Sentiment Analysis）

给定配对的推文文本与图片，预测其情感标签（三分类：`positive` / `neutral` / `negative`）。
本仓库实现了基于冻结预训练双编码器特征 + **跨模态注意力门控融合网络（CMA-Fusion）** 的多模态情感分类模型，
并加入**检索增强的 kNN 后验混合分支**、**多视角集成（清洗文本 / 原始文本 / 早期融合）**、**权重 EMA** 与完整的可复现验证流程
（参数搜索、消融实验、5 折 OOF、固定轮数扫描、嵌套早停、bootstrap 置信区间与 McNemar 检验、验证集错误分析与可复现报告）。

- 代码：`src/`，测试：`tests/`
- 报告：`report/report.pdf`（源文件 `report/report.html`，由 `report/generate_report.py` 自动生成）
- 测试集预测结果：`outputs/test_with_label.txt`
- GitHub 地址：`https://github.com/4a2b2/lab5`

## 1. 方法概览

| 模块 | 说明 |
|---|---|
| 文本编码器 | `cardiffnlp/twitter-roberta-base-sentiment-latest`（推文领域 RoBERTa，冻结），清洗后推文取最后一层平均池化 → 768 维；同时缓存末层 token 序列用于注意力池化实验 |
| 图像编码器 | CLIP `ViT-B/32`（LAION-2B，冻结），全局特征 → 512 维；另抽取翻转 / 随机裁剪 / 亮度色彩抖动特征用于增广与 TTA 实验 |
| 文本预处理 | 去 URL / @提及 / RT 前缀、解码 HTML 实体、拆分话题标签、压缩拉长词、映射常见颜文字 |
| 融合模型 | **CMA-Fusion**：模态 MLP 投影到 128 维 → 4 个可学习查询对 [t, v] 的多头跨模态注意力 → 模态门控 `g⊙t+(1−g)⊙v` → 拼接 + MLP 分类；训练使用模态 Dropout 与特征 Mixup α=0.4 |
| 训练策略 | AdamW + 余弦退火；固定 6 epoch（由 4/5/6/8/10/12 epoch 的 5 折 OOF 扫描确定）+ 权重 EMA(decay=0.97)；训练折内不选模。另实现余弦退火下限扫描、末轮 SWA 权重平均与 Bootstrapping 噪声鲁棒损失，经 OOF 验证未超过基线，默认不启用 |
| 最终集成 | 三类成员等权平均：清洗文本 CMA-Fusion×8、原始文本 CMA-Fusion×4、早期融合×4（共 16 个模型）；各成员先按种子平均，再等权融合 |
| 检索分支 | **加权 kNN 后验混合**：文本/图像特征各自 L2 归一化后按 0.5/0.5 计算余弦相似度，取 k=40 近邻并按 `softmax(sim/0.07)` 加权投票；最终概率 `p = 0.6·p_ensemble + 0.4·p_kNN`（w 由 OOF 平台确定）。另在 OOF 上对比了 CMA 隐藏层特征检索与 Fisher-LDA 监督度量检索，均未超过原始嵌入检索 |
| 对比模型 | 仅文本、仅图像、早期融合（拼接）、晚期融合（logits 平均）、GMU 门控融合、CMA-Fusion |
| Neutral / 极性专门建模 | 默认关闭、未纳入部署的可选实现：① 两阶段分层分类（neutral vs 非 neutral 与 positive vs negative 两个二分类头，概率按 `p(neg)=p(非neutral)·p(neg|非neutral)`、`p(neutral)`、`p(pos)=p(非neutral)·p(pos|非neutral)` 组合，`model="cma_hier"` / `two_stage=True`）；② 多任务极性辅助头（共享主干的 positive vs negative 二分类头，仅非 neutral 样本计算，总损失 `CE + λ·aux_CE`，`aux_polarity=True`、`aux_polarity_weight=λ`，λ∈{0.1,0.3,0.5}）。验证集 2 种子筛选与固定 6 epoch、2 种子 5 折 OOF 复核均未超过基线，故保持原部署配置 |
| 更严格评估 | 嵌套早停 OOF（内层验证选 epoch，外层验证折完全不参与选模）、bootstrap 95% CI、McNemar 检验、kNN 超参 OOF 网格与 leave-one-fold-out 保守估计、内层验证拟合的模型级温度校准（NLL/ECE 与混合结果，OOF 上对准确率无增益，未采用） |

## 2. 环境依赖

```bash
pip install -r requirements.txt
```

- Python 3.13（Windows / Linux 均可，CPU 即可运行）
- 依赖版本见 `requirements.txt`（`torch==2.15.0`、`transformers==5.26.0`、`open_clip_torch==4.2.1`、`pytest==8.4.2` 等）
- 首次抽取特征需从 Hugging Face 下载模型：`cardiffnlp/twitter-roberta-base-sentiment-latest`、`roberta-base`（仅对照实验）、CLIP `ViT-B/32`（`laion2b_s34b_b79k`）
- 国内网络建议：`export HF_ENDPOINT=https://hf-mirror.com`、`export HF_HUB_DISABLE_XET=1`

## 3. 数据放置

将实验五数据解压到项目根目录，使目录结构为：

```
project5/
├── data/                      # 所有 xxx.jpg 与 xxx.txt（不提交到 git）
├── train.txt                  # guid,tag
├── test_without_label.txt     # guid,null
├── requirements.txt
├── README.md
├── src/
├── tests/
├── outputs/
└── report/
```

## 4. 代码文件结构

```
src/
├── preprocess.py        # 推文文本清洗（URL/@/RT/话题标签/拉长词/颜文字）
├── data.py              # 数据读取、标签映射、分层划分
├── extract_features.py  # 冻结编码器特征抽取与缓存（CLIP 原图/翻转/裁剪/抖动、RoBERTa 均值特征/zero-shot logits/token 序列；自动登记 manifest）
├── cache_manifest.py    # 特征缓存 manifest：sha256 校验、shape、抽取配置与版本记录（--backfill_meta 补齐历史元信息）
├── models.py            # 单模态、Early/Late Fusion、GMU、CMA-Fusion（主模型）、TokenAttentionPooling、两阶段分层与极性辅助头（默认关闭）
├── retrieval.py         # 加权 kNN 检索后验、隐藏特征/LDA 度量检索、概率混合、温度缩放与校准
├── noise.py             # 重复文本冲突统计、训练折标签清洗、低置信筛查
├── stats.py             # bootstrap 置信区间、McNemar 检验
├── train.py             # 训练循环、损失（CE / 加权 CE / Focal / SCE / GCE / Bootstrapping / Mixup / 多任务极性辅助）、EMA / SWA、评估指标
├── run_experiments.py   # 主对比 / 超参数搜索 / 消融 / 验证集集成 / 5 折 OOF 统一入口
├── run_optimizations.py # 优化方向实验：固定轮数扫描、任意配置 OOF、嵌套早停
├── run_extra_optimizations.py # 补充实验：Bootstrapping/增广筛选、隐藏特征/LDA 检索 OOF、温度校准 OOF
├── run_polarity_optimizations.py # neutral/极性专门建模 OOF 复核与基线配对对比（bootstrap CI、McNemar、neutral 指标、错误分布）
├── knn_grid.py          # kNN 超参 OOF 网格与 leave-one-fold-out 选参估计
├── ensemble_oof.py      # 多成员 OOF 集成权重搜索与最终集成产物
├── train_final.py       # 依据 best_config.json 训练最终多成员集成，保存模型权重
├── predict.py           # 加载集成模型，生成测试集预测文件
├── analyze.py           # 复用最终集成验证产物做错误分析、坏例挖掘、注意力统计（不重新训练）
└── make_figures.py      # 生成报告图表

tests/
└── test_pipeline.py     # kNN/隐藏特征与 LDA 检索/混合/温度缩放/清洗/缓存校验/模型(含两阶段与极性辅助)/损失(含多任务)/训练冒烟(含 EMA、SWA、专门建模)/预测格式 单元测试

outputs/
├── cache/               # 特征缓存（.npz/.json）与 manifest.json 校验清单（可重新生成，不提交 git）
├── results/             # 所有实验结果 JSON、OOF 概率、优化实验、注意力统计、坏例
├── checkpoints/         # 最终集成模型权重（不提交 git，可由 train_final 重新生成）
├── splits/              # 训练/验证划分 guid 列表
├── best_config.json     # 最终配置（含 ensemble_members 与 final_epochs）
├── test_with_label.txt  # 测试集预测结果（提交用）
└── *.log                # 实验日志

report/
├── report.html          # 报告源文件（全部数字从 results JSON 读取）
├── report.pdf           # 报告 PDF
├── generate_report.py   # 由实验结果自动生成报告
└── figures/             # 报告插图
```

## 5. 完整执行流程

```bash
# 0) 安装依赖
pip install -r requirements.txt

# 1) 抽取并缓存冻结编码器特征（只需执行一次，CPU 约 25 分钟）
python -m src.extract_features image --offline                                  # CLIP 图像特征 4511x512
python -m src.extract_features image --augment flip --seed 0 --offline           # 翻转图像特征（TTA/增广实验）
python -m src.extract_features image --augment crop --seed 0 --offline           # 随机裁剪图像特征（增广筛选）
python -m src.extract_features image --augment jitter --seed 0 --offline         # 亮度/色彩抖动特征（增广筛选）
python -m src.extract_features text --clean --keep_logits --save_tokens --offline  # 清洗文本 4511x768 + logits + token 序列
python -m src.extract_features text --tag tweet_roberta_raw --offline            # 原始文本（文本清洗/集成消融）
python -m src.extract_features text --text_model roberta-base --tag roberta_base --clean --offline  # 通用领域编码器对照

# 检查特征缓存校验和与清单（--backfill_meta 可为历史缓存补齐抽取元信息与脚本版本记录）
python -m src.cache_manifest --cache_dir outputs/cache --verify
python -m src.cache_manifest --cache_dir outputs/cache --backfill_meta

# 2) 主实验：8 种模型结构 × 5 个随机种子
python -m src.run_experiments --suite main --seeds 42,43,44,45,46

# 3) 超参数调优（3 个种子）与消融实验（3 个种子）
python -m src.run_experiments --suite tuning --seeds 42,43,44
python -m src.run_experiments --suite ablation --seeds 42,43,44

# 4) 优化方向验证：固定轮数扫描、嵌套早停、任意配置 OOF、集成权重、kNN 网格
python -m src.run_optimizations epochs --epochs 4,5,6,8,10,12 --seeds 42,43
python -m src.run_optimizations nested --seeds 42,43
python -m src.run_optimizations oof --name opt_ema --fixed_epochs 6 --seeds 42,43 --overrides '{"ema_decay": 0.97}'
# 补充验证：Bootstrapping 损失 / 余弦退火下限 / SWA / 图像增广（验证集筛选 + 固定轮数 OOF）
python -m src.run_extra_optimizations screen --name loss_bootstrap --overrides '{"loss": "bootstrap", "bootstrap_beta": 0.8}'
python -m src.run_optimizations oof --name opt_bootstrap --fixed_epochs 6 --overrides '{"loss": "bootstrap", "bootstrap_beta": 0.8}'
python -m src.run_optimizations oof --name opt_minlr0 --fixed_epochs 6 --overrides '{"min_lr": 0.0}'
python -m src.run_optimizations oof --name opt_minlr1e4 --fixed_epochs 6 --overrides '{"min_lr": 0.0001}'
python -m src.run_optimizations oof --name opt_swa --fixed_epochs 6 --overrides '{"swa_last": 3}'
# 隐藏层特征 / Fisher-LDA 检索与内层验证温度校准（同一折与种子下输出基线 + 各变体 OOF）
python -m src.run_extra_optimizations knn_temp --fixed_epochs 6 --seeds 42,43
# Confident learning / 低置信筛查（嵌套 OOF：外层训练折内部 4 折 OOF 概率决定清洗）
python -m src.run_extra_optimizations confident --fixed_epochs 6 --seeds 42,43 --threshold 0.5
python -m src.ensemble_oof --members "clean=outputs/results/oof_opt_ema_probs.npz,raw=outputs/results/oof_opt_ema_raw_probs.npz,early=outputs/results/oof_opt_ema_early_probs.npz" \
  --knn_from clean --weights "clean=1,raw=1,early=1" --w_knn 0.40 --save_final oof_final
python -m src.knn_grid --probs outputs/results/oof_final_probs.npz --out outputs/results/knn_grid_oof.json
# neutral 与正负极性翻转专门建模：验证集 2 种子筛选 + 固定 6 epoch、2 种子 5 折 OOF 复核
python -m src.run_extra_optimizations screen --name polar_aux03 --overrides '{"model": "cma", "aux_polarity": true, "aux_polarity_weight": 0.3}'
python -m src.run_extra_optimizations screen --name polar_aux01 --overrides '{"model": "cma", "aux_polarity": true, "aux_polarity_weight": 0.1}'
python -m src.run_extra_optimizations screen --name polar_aux05 --overrides '{"model": "cma", "aux_polarity": true, "aux_polarity_weight": 0.5}'
python -m src.run_extra_optimizations screen --name polar_two_stage --overrides '{"model": "cma_hier"}'
python -m src.run_polarity_optimizations oof --name opt_polar_two_stage --overrides '{"model": "cma_hier"}' --fixed_epochs 6 --seeds 42,43
python -m src.run_polarity_optimizations oof --name opt_polar_aux01 --overrides '{"aux_polarity": true, "aux_polarity_weight": 0.1}' --fixed_epochs 6 --seeds 42,43
python -m src.run_polarity_optimizations oof --name opt_polar_aux03 --overrides '{"aux_polarity": true, "aux_polarity_weight": 0.3}' --fixed_epochs 6 --seeds 42,43
python -m src.run_polarity_optimizations oof --name opt_polar_aux05 --overrides '{"aux_polarity": true, "aux_polarity_weight": 0.5}' --fixed_epochs 6 --seeds 42,43

# 5) 最终配置验证（验证集上的 16 模型集成 + kNN，产物供 analyze 复用）
python -m src.run_experiments --suite final --seeds 42,43,44,45,46 --threads 8

# 6) 使用 outputs/best_config.json 训练最终集成（成员、权重、epoch 与 EMA 均从配置读取）
python -m src.train_final --config outputs/best_config.json --threads 8

# 7) 预测测试集（16 模型加权平均后再与全量训练集 kNN 后验按 w=0.40 混合）
python -m src.predict --out outputs/test_with_label.txt

# 8) 验证集错误分析（直接复用第 5 步产物，不重新训练）、生成报告图表和 PDF
python -m src.analyze
python -m src.make_figures
python report/generate_report.py

# 9) 单元 / 冒烟测试
python -m pytest tests -q
```

> 说明：特征缓存写入时会自动登记 sha256 到 `outputs/cache/manifest.json`，`FeatureStore` 加载时校验；换机器只需重新运行第 1 步或复制缓存并运行 `--verify`。第 5–8 步在 CPU 上均可数分钟内复现。

## 6. 实验结果摘要（详见 `report/report.pdf`）

验证集 801 条（训练/验证划分 seed=42）；除注明外为 5 种子均值±标准差：

| 模型 | Accuracy (%) | Macro-F1 (%) |
|---|---|---|
| 仅文本（tweet-RoBERTa 特征） | 72.7 ± 0.2 | 61.5 ± 0.5 |
| 仅图像（CLIP 特征） | 68.6 ± 0.7 | 58.7 ± 1.2 |
| 早期融合 | 74.6 ± 1.2 | 65.2 ± 0.6 |
| 晚期融合 | 74.6 ± 1.0 | 64.3 ± 0.9 |
| GMU 门控融合 | 74.7 ± 0.6 | 65.7 ± 0.7 |
| CMA-Fusion（基础配置） | 74.3 ± 0.5 | 65.4 ± 0.3 |
| CMA-Fusion + 调参（Mixup α=0.4，3 种子均值） | 76.0 ± 0.5 | 66.9 ± 0.6 |
| 最终 16 模型集成（clean/raw/early + EMA，固定 6 epoch，验证集） | 77.0 | 67.1 |
| **最终 16 模型集成 + kNN 混合（w=0.40，验证集）** | **77.8** | **67.8** |

- 多模态优于任一单模态（最终验证集模型相对仅文本 +5.1pp Acc / +6.3pp Macro-F1；相对仅图像 +9.2pp Acc / +9.1pp Macro-F1）。
- 更严格的 5 折 OOF（固定 6 epoch、不触碰验证折）：最终等权集成神经分支 76.55% / 65.96% → 加 kNN 后 **77.18% / 65.82%**；嵌套早停 OOF 为 **77.10% / 65.57%**（bootstrap 95% CI 75.8%–78.4%；McNemar 神经 vs +kNN：b/c=74/119，p=0.0015）；kNN 超参 OOF 网格 Accuracy 在 76.55%–77.45% 之间，平台中部固定配置 77.18%，leave-one-fold-out 选参保守估计 77.08%。
- 固定轮数扫描（OOF，2 种子）：4/5/6 epoch 为宽平台（+kNN Acc 76.9/76.9/76.8%），8/10/12 epoch 单调下降（76.6/76.1/75.6%），故最终由 8 epoch 改为 6 epoch。
- 优化方向验证（验证集 2 种子筛选 + 固定 6 epoch、2 种子 5 折 OOF 复核）：
  - token 级注意力池化（验证集筛选 75.3% vs 基线 75.9%）、重复冲突标签整组删除（75.0%）/多数重标（74.0%）、SCE（75.0%）/GCE（74.0%）、训练期翻转增强（74.4%）均未超过基线，未采用（实现与实验已保留在代码和结果 JSON 中）。
  - 标签噪声与 token 池化的固定 6 epoch、2 种子 5 折 OOF 复核（基线神经 75.98% / 65.81%，+kNN 76.83% / 65.89%；清洗策略同步作用于神经分支与 kNN 索引）：SCE 神经 75.55% / 64.72%、+kNN 76.83% / 65.70%；GCE 神经 74.85% / 51.07%、+kNN 75.05% / 51.22%；重复冲突整组删除 神经 76.05% / 65.69%、+kNN 76.53% / 64.93%；按多数重标 神经 75.52% / 65.44%、+kNN 76.28% / 65.36%；均未带来稳定收益，不采用。token 注意力池化神经 OOF 略高（含 mean 残差 76.08% / 65.97%，纯学习池化 76.22% / 66.27%），但 +kNN 为 77.03% / 65.78% 与 77.05% / 65.80%（Macro-F1 未提升），且验证集筛选明显低于基线，口径方向不一致，仍保持向量输入。
  - 随机裁剪（74.8%）与亮度/色彩抖动（74.6%）增广同样低于基线 75.9%，三种增广缓存（flip/crop/jitter）均已生成并登记 manifest，但未启用。
  - 权重 EMA 在固定 6 epoch OOF 上稳定提升神经分支（75.75%→75.98% Acc、65.54%→65.81% Macro-F1），采用 decay=0.97。
  - 推理期翻转 TTA 在固定 6 epoch OOF 上无增益（+kNN Acc 76.85%→76.85%，Macro-F1 65.93%→65.81%），未启用。
  - `select_metric="accuracy"` 使神经 OOF 76.48%，但 Macro-F1 降至 64.3% 且混合后不优于基线，未采用。
  - 余弦退火下限与 SWA（基线 76.83% / 65.89%）：min_lr=0 为 76.83% / 65.92%，min_lr=1e-4 为 76.83% / 66.04%，末 3 个 epoch 的 SWA 权重平均为 76.92% / 65.87%，均未超过或基本持平基线，保持 min_lr=1e-5、不启用 SWA。
  - Bootstrapping 损失（β=0.8）：验证集筛选 Acc 75.97%（持平）、Macro-F1 67.39%（+0.7pp）；固定轮数 OOF +kNN 为 77.03% / 65.87%（基线 76.83% / 65.89%），仅 Acc +0.2pp、Macro-F1 持平，在折/种子波动范围内，未采用。
  - kNN 检索空间升级：CMA 隐藏层特征 kNN 单独 Accuracy 76.0%（高于原始嵌入 kNN 的 75.5%），但与同源神经分支混合后仅 75.70% / 65.52%（基线 76.83% / 65.89%）；Fisher-LDA 监督度量投影 kNN 单独 74.5%、混合 75.50% / 65.21%；两者平均 75.67% / 65.31%；均未超过基线，保持原始嵌入检索空间。
  - 模型级温度校准：每折在训练折内部 8:2 拟合温度 T（范围 1.00–1.06，均值 1.03），神经分支 NLL 0.581→0.581、ECE 0.031→0.029，与 kNN 混合后 76.83% / 65.84%（未校准 76.83% / 65.89%），无准确率增益，未引入。
  - Confident learning / 低置信筛查（嵌套 OOF：外层训练折内部再划 4 折 OOF 概率决定清洗，阈值 0.5；kNN 索引同步清洗）：不清洗基线 76.83% / 65.89%；高置信冲突重复样本删除（每折约 15 条）76.60% / 65.59%，按多数重标（每折约 12 条）76.60% / 65.67%，全局低置信删除（每折约 880 条，p_true<0.5）76.17% / 64.10%，均未超过基线，不执行 confident learning 清洗。
  - neutral 与正负极性翻转专门建模（均默认关闭，未采用；基线神经 75.98% / 65.81%、+kNN 76.83% / 65.89%，基线 neutral Recall/F1：神经 38.2% / 43.9%、+kNN 33.9% / 42.5%）：
    - 验证集 2 种子筛选（基线 75.97% / 66.67%）：两阶段分层 74.97% / 66.38%，极性辅助 λ=0.1 为 75.34% / 66.20%、λ=0.3 为 75.16% / 66.47%、λ=0.5 为 75.34% / 67.14%（Acc 均低于基线，仅 λ=0.5 的 Macro-F1 略高）。
    - OOF 复核（固定 6 epoch、2 种子、5 折，+kNN w=0.40）：两阶段分层神经 75.92% / 65.53%（neutral R/F1 37.5% / 43.3%）、+kNN 76.75% / 65.77%（33.2% / 42.4%；相对基线 −0.08 / −0.13pp，McNemar b/c=74/77，p=0.871）；极性辅助 λ=0.1 神经 76.42% / 66.27%（38.9% / 44.5%）、+kNN 76.90% / 65.85%（33.4% / 42.1%；+0.08 / −0.05pp，p=0.859）；λ=0.3 神经 76.32% / 66.05%（37.9% / 44.0%）、+kNN 76.80% / 65.54%（32.5% / 41.3%；−0.02 / −0.36pp，p=1.000）；λ=0.5 神经 76.32% / 65.97%（37.5% / 43.7%）、+kNN 76.95% / 65.65%（32.2% / 41.5%；+0.12 / −0.24pp，p=0.734）。神经分支个别候选 Acc/Macro-F1 略有提升，但与 kNN 混合后均未同时提升 Acc 与 Macro-F1、neutral 召回均下降，且 McNemar 均不显著（p≥0.19），故保持现有部署配置。
- 最终 16 模型集成 + kNN 在全部 4000 条训练数据上训练/建索引，测试集 511 条预测分布：positive 320（62.6%）、negative 160（31.3%）、neutral 31（6.1%）；kNN 混合改变了 28 条测试样本的预测，分布与训练集先验接近。

## 7. 参考仓库与论文

- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, ICML 2021) — 图像编码器
- Barbieri et al. *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification* (Findings of EMNLP 2020) / `cardiffnlp/twitter-roberta-base-sentiment-latest` 模型卡
- Liu et al. *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (2019)
- Arevalo et al. *Gated Multimodal Units for Information Fusion* (ICLR Workshop 2017) — GMU 融合对照
- Lin et al. *Focal Loss for Dense Object Detection* (ICCV 2017) — Focal Loss 对照
- Wang et al. *Symmetric Cross Entropy for Robust Learning with Noisy Labels* (ICCV 2019) — SCE 对照
- Zhang & Sabuncu *Generalized Cross Entropy Loss for Training Deep Neural Networks with Noisy Labels* (NeurIPS 2018) — GCE 对照
- Zhang et al. *mixup: Beyond Empirical Risk Minimization* (ICLR 2018) — 特征 Mixup 增广
- open_clip: https://github.com/mlfoundations/open_clip
- 课程参考格式：https://github.com/RecklessRonan/GloGNN/blob/master/readme.md
- Reed et al. *Training Deep Neural Networks on Noisy Labels with Bootstrapping* (ICLR Workshop 2015) — Bootstrapping 损失对照
