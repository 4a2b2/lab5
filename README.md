# 实验五：多模态情感分析（Multimodal Sentiment Analysis）

给定配对的推文文本与图片，预测其情感标签（三分类：`positive` / `neutral` / `negative`）。
本仓库实现了基于冻结预训练双编码器特征 + **跨模态注意力门控融合网络（CMA-Fusion）** 的多模态情感分类模型，
包含完整的参数搜索、消融实验、验证集错误分析与可复现流程。

- 代码：`src/`
- 报告：`report/report.pdf`（源文件 `report/report.html`，由 `report/generate_report.py` 自动生成）
- 测试集预测结果：`outputs/test_with_label.txt`
- GitHub 地址：`https://github.com/YOUR_GITHUB_ID/multimodal-sentiment-analysis-lab5`（请替换为你自己的仓库地址，并同步修改 `report/generate_report.py` 中 `GITHUB_URL` 后重新生成报告）

## 1. 方法概览

| 模块 | 说明 |
|---|---|
| 文本编码器 | `cardiffnlp/twitter-roberta-base-sentiment-latest`（推文领域 RoBERTa，冻结），清洗后推文取最后一层平均池化 → 768 维 |
| 图像编码器 | CLIP `ViT-B/32`（LAION-2B，冻结），全局特征 → 512 维 |
| 文本预处理 | 去 URL / @提及 / RT 前缀、解码 HTML 实体、拆分话题标签、压缩拉长词、映射常见颜文字 |
| 融合模型 | **CMA-Fusion**：模态 MLP 投影到 128 维 → 4 个可学习查询对 [t, v] 的多头跨模态注意力 → 模态门控 `g⊙t+(1−g)⊙v` → 拼接 + MLP 分类；训练时使用模态 Dropout 与特征 Mixup |
| 对比模型 | 仅文本、仅图像、早期融合（拼接）、晚期融合（logits 平均）、GMU 门控融合、CMA-Fusion |
| 训练策略 | 分层 8:2 划分（seed=42，训练 3199 / 验证 801）；AdamW + 余弦退火；验证集 Macro-F1 早停；多随机种子均值±标准差；最终在全部 4000 条上训练 3 个随机种子模型（8 epoch，Mixup α=0.4）并做概率平均集成预测测试集 |

## 2. 环境依赖

```bash
pip install -r requirements.txt
```

- Python 3.13（Windows / Linux 均可，CPU 即可运行）
- 依赖版本见 `requirements.txt`（`torch==2.15.0`、`transformers==5.26.0`、`open_clip_torch==4.2.1` 等）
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
├── outputs/
└── report/
```

## 4. 代码文件结构

```
src/
├── preprocess.py        # 推文文本清洗（URL/@/RT/话题标签/拉长词/颜文字）
├── data.py              # 数据读取、标签映射、分层划分
├── extract_features.py  # 冻结编码器特征抽取与缓存（CLIP 图像 / RoBERTa 文本）
├── models.py            # 单模态、Early/Late Fusion、GMU、CMA-Fusion（主模型）
├── train.py             # 训练循环、损失（CE / 加权 CE / Focal / Mixup）、评估指标
├── run_experiments.py   # 主对比 / 超参数搜索 / 消融实验统一入口
├── train_final.py       # 最终模型多随机种子集成训练，保存模型权重
├── predict.py           # 加载集成模型，生成测试集预测文件
├── analyze.py           # 验证集错误分析、坏例挖掘、跨模态注意力统计
└── make_figures.py      # 生成报告图表

outputs/
├── cache/               # 特征缓存（.npz/.json，可重新生成，不提交 git）
├── results/             # 所有实验结果 JSON、注意力统计、坏例
├── checkpoints/         # 最终集成模型权重（不提交 git，可由 train_final 重新生成）
├── splits/              # 训练/验证划分 guid 列表
├── best_config.json     # 调参选出的最终配置
├── test_with_label.txt  # 测试集预测结果（提交用）
└── *.log                # 实验日志

report/
├── report.html          # 报告源文件
├── report.pdf           # 报告 PDF（5 页）
├── generate_report.py   # 由实验结果自动生成报告
└── figures/             # 报告插图
```

## 5. 完整执行流程

```bash
# 0) 安装依赖
pip install -r requirements.txt

# 1) 抽取并缓存冻结编码器特征（只需执行一次，CPU 约 25 分钟）
python -m src.extract_features image --offline                            # CLIP 图像特征 4511x512
python -m src.extract_features text --clean --keep_logits --offline       # tweet-RoBERTa（清洗文本）4511x768 + zero-shot logits
python -m src.extract_features text --tag tweet_roberta_raw --offline      # 原始文本（文本清洗消融）
python -m src.extract_features text --text_model roberta-base --tag roberta_base --clean --offline  # 通用领域编码器对照

# 2) 主实验：8 种模型结构 × 5 个随机种子
python -m src.run_experiments --suite main --seeds 42,43,44,45,46

# 3) 超参数调优（3 个种子）与消融实验（3 个种子）
python -m src.run_experiments --suite tuning --seeds 42,43,44
python -m src.run_experiments --suite ablation --seeds 42,43,44

# 4) 使用 outputs/best_config.json（Mixup α=0.4）训练最终 3 种子集成模型
python -m src.train_final --config outputs/best_config.json --n_models 3 --epochs 8

# 5) 预测测试集，生成 outputs/test_with_label.txt
python -m src.predict --out outputs/test_with_label.txt

# 6) 验证集错误分析与注意力统计、生成报告图表和 PDF
python -m src.analyze
python -m src.make_figures
python report/generate_report.py
```

> 说明：第 1 步完成后特征缓存在 `outputs/cache/`，之后所有实验与预测都可离线秒级复现（CPU 约 1 分钟内完成训练）。

## 6. 实验结果摘要（详见 `report/report.pdf`）

验证集 801 条（训练/验证划分 seed=42），5 种子均值±标准差：

| 模型 | Accuracy (%) | Macro-F1 (%) |
|---|---|---|
| 仅文本（tweet-RoBERTa 特征） | 72.7 ± 0.2 | 61.5 ± 0.5 |
| 仅图像（CLIP 特征） | 68.6 ± 0.7 | 58.7 ± 1.2 |
| 早期融合 | 74.6 ± 1.2 | 65.2 ± 0.6 |
| 晚期融合 | 74.6 ± 1.0 | 64.3 ± 0.9 |
| GMU 门控融合 | 74.7 ± 0.6 | 65.7 ± 0.7 |
| CMA-Fusion（基础配置） | 74.3 ± 0.5 | 65.4 ± 0.3 |
| **CMA-Fusion + 调参（Mixup α=0.4，3 种子）** | **76.0 ± 0.5** | **66.9 ± 0.6** |

- 多模态优于任一单模态（相对仅文本 +3.3pp Acc / +5.5pp Macro-F1；相对仅图像 +7.4pp Acc / +8.2pp Macro-F1）。
- 消融：推文领域文本编码器显著优于通用 roberta-base（+1.7pp Acc / +2.3pp Macro-F1）；文本清洗无显著影响（原始文本基础配置略高，Mixup 下两者接近）；类别加权 CE / Focal Loss 未超过普通 CE；模态 Dropout 单独收益有限；特征 Mixup 带来最稳定提升（+1.7pp Acc / +1.5pp Macro-F1）。
- 最终 3 种子集成模型在全部 4000 条训练数据上训练，测试集 511 条预测分布：positive 315（61.6%）、negative 152（29.7%）、neutral 44（8.6%）。

## 7. 参考仓库与论文

- Radford et al. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP, ICML 2021) — 图像编码器
- Barbieri et al. *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification* (Findings of EMNLP 2020) / `cardiffnlp/twitter-roberta-base-sentiment-latest` 模型卡
- Liu et al. *RoBERTa: A Robustly Optimized BERT Pretraining Approach* (2019)
- Arevalo et al. *Gated Multimodal Units for Information Fusion* (ICLR Workshop 2017) — GMU 融合对照
- Lin et al. *Focal Loss for Dense Object Detection* (ICCV 2017) — Focal Loss 对照
- Zhang et al. *mixup: Beyond Empirical Risk Minimization* (ICLR 2018) — 特征 Mixup 增广
- open_clip: https://github.com/mlfoundations/open_clip
- 课程参考格式：https://github.com/RecklessRonan/GloGNN/blob/master/readme.md
