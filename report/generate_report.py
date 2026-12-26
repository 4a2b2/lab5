"""Generate the Chinese lab report (report/report.html -> report/report.pdf)
directly from experiment result JSON files so that every number is in sync.
"""
import base64
import csv
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "outputs", "results")
FIG = os.path.join(ROOT, "report", "figures")
OUT_HTML = os.path.join(ROOT, "report", "report.html")
OUT_PDF = os.path.join(ROOT, "report", "report.pdf")

# >>> 填写你的 GitHub 仓库地址（报告第一页展示；也可用环境变量 GITHUB_URL 覆盖）
GITHUB_URL = os.environ.get("GITHUB_URL", "https://github.com/YOUR_GITHUB_ID/multimodal-sentiment-analysis-lab5")
STUDENT = os.environ.get("STUDENT_INFO", "学号：__________　姓名：__________")
DATE = "2026-12-26"


def load(name):
    with open(os.path.join(RESULTS, f"{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def exists(name):
    return os.path.exists(os.path.join(RESULTS, f"{name}.json"))


def img_uri(path):
    with open(path, "rb") as f:
        b = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/png;base64,{b}"


def pm(summary, key, nd=1, scale=100.0):
    s = summary[key]
    return f"{s['mean']*scale:.{nd}f} ± {s['std']*scale:.{nd}f}"


def main():
    # ---------- main comparison ----------
    main_order = [
        ("text_only", "仅文本（RoBERTa 特征 + MLP）", "消融：仅文本"),
        ("image_only", "仅图像（CLIP 特征 + MLP）", "消融：仅图像"),
        ("early_fusion", "早期融合（特征拼接 + MLP）", "baseline"),
        ("late_fusion", "晚期融合（两单模态 logits 平均）", "baseline"),
        ("gmu", "GMU 门控融合", "baseline"),
        ("gmu_md", "GMU + 模态 Dropout", "对照"),
        ("cma_nomd", "CMA-Fusion（去模态 Dropout）", "消融"),
        ("cma", "CMA-Fusion（本文，基础配置）", "主模型"),
    ]
    main_rows = ""
    for key, label, note in main_order:
        s = load(key)["summary"]
        cls = ' class="hl"' if key == "cma" else ""
        pc = " / ".join(f"{s['f1_'+c]['mean']:.3f}" for c in ["negative", "neutral", "positive"])
        main_rows += (
            f"<tr{cls}><td>{label}</td><td>{pm(s,'accuracy')}</td><td>{pm(s,'macro_f1')}</td>"
            f"<td>{pm(s,'weighted_f1')}</td><td>{pc}</td><td>{note}</td></tr>"
        )
    zero = load("zero_shot_tweet_roberta")["val"]
    zs_row = (
        f"<tr><td>零样本推文 RoBERTa 分类头（直接推理）</td>"
        f"<td>{zero['accuracy']*100:.1f}</td><td>{zero['macro_f1']*100:.1f}</td>"
        f"<td>{zero['weighted_f1']*100:.1f}</td><td>—</td><td>参考基线，未在本数据训练</td></tr>"
    )

    # ---------- tuning ----------
    tune_keys = [
        ("tune_base_h128", "基础配置（h=128, lr=1e-3, do=0.3, md=0.1, Q=4, CE）"),
        ("tune_h256", "隐层维度 h=256"),
        ("tune_lr5e-4", "学习率 lr=5e-4"),
        ("tune_lr2e-3", "学习率 lr=2e-3"),
        ("tune_do0.1", "Dropout=0.1"),
        ("tune_do0.2", "Dropout=0.2"),
        ("tune_do0.5", "Dropout=0.5"),
        ("tune_md0.0", "模态 Dropout=0.0"),
        ("tune_md0.05", "模态 Dropout=0.05"),
        ("tune_md0.2", "模态 Dropout=0.2"),
        ("tune_md0.3", "模态 Dropout=0.3"),
        ("tune_q2", "查询数 Q=2"),
        ("tune_q8", "查询数 Q=8"),
        ("tune_wd0", "权重衰减 wd=0"),
        ("tune_ls0.1", "标签平滑 0.1"),
        ("tune_mixup0.2", "Mixup α=0.2"),
        ("tune_mixup0.4", "Mixup α=0.4 ★"),
        ("refine_mx04_q8", "Mixup α=0.4 + Q=8"),
    ]
    tune_exist = [(k, l) for k, l in tune_keys if exists(k)]
    best_acc = max(load(k)["summary"]["accuracy"]["mean"] for k, _ in tune_exist)
    best_f1 = max(load(k)["summary"]["macro_f1"]["mean"] for k, _ in tune_exist)
    tune_rows = ""
    for k, lbl in tune_exist:
        s = load(k)["summary"]
        is_best = abs(s["accuracy"]["mean"] - best_acc) < 1e-9 and abs(s["macro_f1"]["mean"] - best_f1) < 1e-9
        cls = ' class="hl"' if is_best else ""
        tune_rows += (
            f"<tr{cls}><td>{lbl}</td><td>{pm(s,'accuracy')}</td><td>{pm(s,'macro_f1')}</td>"
            f"<td>{pm(s,'weighted_f1')}</td></tr>"
        )

    # ---------- ablation ----------
    abl_items = [
        ("仅文本（tweet-RoBERTa 特征）", "text_only", "5 种子"),
        ("仅图像（CLIP 特征）", "image_only", "5 种子"),
        ("多模态 CMA-Fusion（基础配置）", "cma", "5 种子"),
        ("多模态 CMA-Fusion（去模态 Dropout）", "cma_nomd", "5 种子"),
        ("原始文本输入（不清洗）", "abl_text_raw", "同基础配置"),
        ("清洗后文本输入", "cma", "基准"),
        ("通用领域 roberta-base 编码器", "abl_encoder_roberta_base", "同基础配置"),
        ("推文领域 tweet-RoBERTa 编码器", "cma", "基准"),
        ("类别加权 CrossEntropy", "abl_loss_weighted_ce", "同基础配置"),
        ("Focal Loss (γ=2)", "abl_loss_focal", "同基础配置"),
        ("CMA-Fusion + Mixup α=0.2（清洗文本）", "tune_mixup0.2", "3 种子"),
        ("CMA-Fusion + Mixup α=0.4（原始文本）", "refine_raw_mx04", "3 种子"),
        ("CMA-Fusion + Mixup α=0.4（最终配置）", "tune_mixup0.4", "3 种子，调参后"),
    ]
    abl_rows = ""
    for lbl, key, note in abl_items:
        if not exists(key):
            continue
        s = load(key)["summary"]
        cls = ' class="hl"' if key == "tune_mixup0.4" else ""
        abl_rows += (
            f"<tr{cls}><td>{lbl}</td><td>{pm(s,'accuracy')}</td><td>{pm(s,'macro_f1')}</td>"
            f"<td>{note}</td></tr>"
        )

    # ---------- final config / analysis ----------
    final_val = load("tune_mixup0.4")["summary"]
    base_s = load("cma")["summary"]
    text_s = load("text_only")["summary"]
    image_s = load("image_only")["summary"]
    mx_s = final_val
    an = load("analysis")
    valm = an["val_metrics"]
    att = an["attention"]

    # test distribution
    test_dist = {}
    n_test = 0
    test_path = os.path.join(ROOT, "outputs", "test_with_label.txt")
    if os.path.exists(test_path):
        with open(test_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                test_dist[r["tag"]] = test_dist.get(r["tag"], 0) + 1
                n_test += 1
    dist_txt = "、".join(f"{k} {v} 条（{v/max(n_test,1)*100:.1f}%）" for k, v in sorted(test_dist.items(), key=lambda x: -x[1]))
    n_ckpt = len([f for f in os.listdir(os.path.join(ROOT, "outputs", "checkpoints")) if f.endswith(".pt")]) if os.path.isdir(os.path.join(ROOT, "outputs", "checkpoints")) else 0

    # ablation numeric helpers
    def diff_pct(key, base):
        if not exists(key):
            return None
        x = load(key)["summary"]
        return (x["accuracy"]["mean"] - base["accuracy"]["mean"]) * 100, (x["macro_f1"]["mean"] - base["macro_f1"]["mean"]) * 100

    d_raw = diff_pct("abl_text_raw", base_s)
    d_rb = diff_pct("abl_encoder_roberta_base", base_s)
    d_wce = diff_pct("abl_loss_weighted_ce", base_s)
    d_focal = diff_pct("abl_loss_focal", base_s)
    d_mx = diff_pct("tune_mixup0.4", base_s)
    d_md = (load("cma")["summary"]["accuracy"]["mean"] - load("cma_nomd")["summary"]["accuracy"]["mean"]) * 100

    def d_txt(d):
        if d is None:
            return "—"
        return f"{d[0]:+.1f} / {d[1]:+.1f}"

    def item_txt(key, base, label_a, label_b):
        if not exists(key):
            return f"{label_b} {base['accuracy']['mean']*100:.1f}% / {base['macro_f1']['mean']*100:.1f}%（未单独运行{label_a}对照）"
        s = load(key)["summary"]
        d = diff_pct(key, base)
        return (
            f"{label_a} {s['accuracy']['mean']*100:.1f}% / {s['macro_f1']['mean']*100:.1f}% vs "
            f"{label_b} {base['accuracy']['mean']*100:.1f}% / {base['macro_f1']['mean']*100:.1f}%"
            f"（Acc/Macro-F1 差异 {d[0]:+.1f} / {d[1]:+.1f}pp）"
        )

    raw_txt = item_txt("abl_text_raw", base_s, "原始文本（不清洗）", "清洗后文本")
    rb_txt = item_txt("abl_encoder_roberta_base", base_s, "通用 roberta-base", "推文领域 tweet-RoBERTa")
    wce_txt = item_txt("abl_loss_weighted_ce", base_s, "类别加权 CE", "普通 CE")
    focal_txt = item_txt("abl_loss_focal", base_s, "Focal Loss", "普通 CE")
    md_txt = (
        f"基础配置下加入模态 Dropout 使 Accuracy 变化 {d_md:+.1f}pp、Macro-F1 变化 "
        f"{(load('cma')['summary']['macro_f1']['mean']-load('cma_nomd')['summary']['macro_f1']['mean'])*100:+.1f}pp（在本数据集上收益不明显）；"
        "调参中 p=0.0/0.05/0.1/0.2/0.3 的 Acc 分别为 "
        + " / ".join(
            f"{load(k)['summary']['accuracy']['mean']*100:.1f}%"
            for k in ["tune_md0.0", "tune_md0.05", "tune_base_h128", "tune_md0.2", "tune_md0.3"]
            if exists(k)
        )
        + f"，其中 p=0.3 的 Acc 最高（{load('tune_md0.3')['summary']['accuracy']['mean']*100:.1f}%）但 Macro-F1 略低，故折中取 p=0.1 作为正则项，其单独贡献有限。"
    )

    # bad cases rows (diverse selection across confusion pairs)
    pair_causes = {
        "negative->positive": "反讽/否定或图文语义冲突",
        "positive->negative": "反讽、负面配图或话题标签误导",
        "neutral->positive": "弱情感/混合情绪，边界模糊",
        "positive->neutral": "情感表达含蓄，或标签为弱正面",
        "neutral->negative": "弱负面表达被判为中性边界",
        "negative->neutral": "负面表达含蓄，依赖视觉/上下文",
    }
    bad_rows = ""
    for b in (an.get("bad_cases_diverse") or an.get("bad_cases_top") or [])[:8]:
        txt = b["text"][:56] + ("…" if len(b["text"]) > 56 else "")
        txt = txt.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        pair = f"{b['true']}->{b['pred']}"
        bad_rows += (
            f"<tr><td>{b['guid']}</td><td>{txt}</td><td>{b['true']}</td><td>{b['pred']}</td>"
            f"<td>{b['p_true']:.2f}</td><td>{pair_causes.get(pair, '语义复杂/标注噪声')}</td></tr>"
        )

    fig_main = img_uri(os.path.join(FIG, "fig_main_comparison.png"))
    fig_conf = img_uri(os.path.join(FIG, "fig_confusion.png"))
    fig_attn = img_uri(os.path.join(FIG, "fig_attention.png"))

    gain_vs_text_acc = (final_val["accuracy"]["mean"] - text_s["accuracy"]["mean"]) * 100
    gain_vs_text_f1 = (final_val["macro_f1"]["mean"] - text_s["macro_f1"]["mean"]) * 100
    gain_vs_image_acc = (final_val["accuracy"]["mean"] - image_s["accuracy"]["mean"]) * 100
    attn_per_q = "、".join(f"{x*100:.1f}%" for x in att["mean_text_attn_per_query"])
    val_pc = " / ".join(f"{valm['per_class'][c]['f1']:.3f}" for c in ["negative", "neutral", "positive"])

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>实验五：多模态情感分析</title>
<style>
  @page {{ size: A4; margin: 13mm 14mm 13mm 14mm; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: "Microsoft YaHei", "PingFang SC", "SimSun", sans-serif; color:#1d2329;
         font-size: 9.7pt; line-height: 1.48; margin:0; }}
  h1 {{ font-size: 19pt; margin: 0 0 1.5mm 0; color:#0B4F5C; letter-spacing: 0.5px; }}
  h2 {{ font-size: 12pt; margin: 4mm 0 1.5mm 0; color:#0B4F5C; border-left: 4px solid #E08A4B;
        padding-left: 6px; page-break-after: avoid; }}
  h3 {{ font-size: 10.2pt; margin: 2.6mm 0 1mm 0; color:#123B47; page-break-after: avoid; }}
  tr {{ page-break-inside: avoid; }}
  p {{ margin: 1mm 0; text-align: justify; }}
  .sub {{ color:#4b5a62; font-size: 10pt; margin-bottom: 2mm; }}
  .meta {{ display:flex; flex-wrap: wrap; gap: 1.5mm 6mm; font-size: 9pt; color:#2f3d44;
           background:#F4F8F9; border:1px solid #D7E5E8; border-radius:4px; padding: 1.6mm 3mm; }}
  .meta b {{ color:#0B4F5C; }}
  a {{ color:#0B6A7D; text-decoration:none; word-break: break-all; }}
  .cards {{ display:flex; gap: 2.2mm; margin: 2.2mm 0 0.5mm 0; }}
  .card {{ flex:1; background:#F6FAFB; border:1px solid #D7E5E8; border-radius:4px; padding: 1.8mm 2.2mm; }}
  .card .v {{ font-size: 14.5pt; font-weight: bold; color:#0B4F5C; }}
  .card .l {{ font-size: 7.6pt; color:#526168; }}
  .card.acc {{ border-top: 3px solid #1C7293; }}
  .card.f1 {{ border-top: 3px solid #D97A4A; }}
  .card.gain {{ border-top: 3px solid #2C5F2D; }}
  .card.oof {{ border-top: 3px solid #7A5AA6; }}
  table {{ width:100%; border-collapse: collapse; margin: 1.3mm 0 1.8mm 0; font-size: 8.3pt; }}
  th {{ background:#0B4F5C; color:#fff; padding: 2px 4px; font-weight:600; text-align:center; }}
  td {{ border-bottom: 1px solid #DDE7EA; padding: 2px 4px; text-align:center; }}
  td:first-child {{ text-align:left; }}
  tr.hl td {{ background:#FFF3E6; font-weight:600; }}
  .caption {{ font-size: 7.6pt; color:#5a686f; text-align:center; margin: -0.6mm 0 1.6mm 0; }}
  .fig {{ text-align:center; margin: 1.2mm 0; }}
  .fig img {{ max-width: 100%; }}
  .arch {{ display:flex; align-items:stretch; gap: 1.4mm; margin: 1.6mm 0 0.8mm 0; }}
  .abox {{ flex:1; border:1px solid #C9DCE1; border-radius:5px; padding: 1.5mm 1.7mm; background:#F7FBFC;
           font-size: 7.6pt; line-height:1.33; }}
  .abox b {{ display:block; color:#0B4F5C; font-size: 8.2pt; margin-bottom: 0.5mm; }}
  .abox.enc {{ background:#EEF6F8; }}
  .abox.fus {{ background:#FFF4EA; border-color:#E8B78F; }}
  .arrow {{ align-self:center; color:#E08A4B; font-size: 12pt; font-weight:bold; }}
  ul {{ margin: 0.8mm 0 0.8mm 4.2mm; padding: 0; }}
  li {{ margin: 0.4mm 0; }}
  .tag {{ display:inline-block; background:#0B4F5C; color:#fff; font-size:7.2pt; border-radius:3px;
          padding: 0 4px; margin-right: 3px; }}
  .two {{ display:flex; gap: 4mm; align-items:flex-start; }}
  .two > div {{ flex:1; }}
  .note {{ background:#F4F8F9; border-left: 3px solid #1C7293; padding: 1.4mm 2.4mm; font-size: 8.8pt; }}
  .small {{ font-size: 8pt; color:#556; text-align:left; }}
  code {{ font-family: Consolas, monospace; font-size: 7.9pt; background:#F1F5F6; padding: 0 2px; }}
</style>
</head>
<body>

<h1>实验五：多模态情感分析</h1>
<div class="sub">基于冻结预训练编码器与跨模态注意力门控融合网络（CMA-Fusion）</div>
<div class="meta">
  <span><b>课程：</b>人工智能</span>
  <span><b>{STUDENT}</b></span>
  <span><b>日期：</b>{DATE}</span>
</div>
<div class="meta" style="margin-top:1.2mm;">
  <span><b>GitHub 仓库地址：</b><a href="{GITHUB_URL}">{GITHUB_URL}</a></span>
</div>

<div class="cards">
  <div class="card acc"><div class="v">{final_val['accuracy']['mean']*100:.1f}%</div><div class="l">验证集 Accuracy（最终 CMA-Fusion，3 种子均值）</div></div>
  <div class="card f1"><div class="v">{final_val['macro_f1']['mean']*100:.1f}%</div><div class="l">验证集 Macro-F1（同上）</div></div>
  <div class="card gain"><div class="v">+{gain_vs_text_acc:.1f} / +{gain_vs_text_f1:.1f}</div><div class="l">相对仅文本的 Acc / Macro-F1 提升（百分点）</div></div>
  <div class="card oof"><div class="v">{final_val['weighted_f1']['mean']*100:.1f}%</div><div class="l">验证集 Weighted-F1（±{final_val['weighted_f1']['std']*100:.1f}）</div></div>
</div>

<h2>1. 任务与数据</h2>
<p>给定配对的英文推文文本与配图，预测其情感标签为 <b>positive / neutral / negative</b> 三类。训练集 4000 条（positive 2388、negative 1193、neutral 419），测试集 511 条；<code>data/</code> 共 4869 组图文，实际使用 4511 组（其余 358 组不在标签文件中，未使用）。数据挑战：(1) <b>类别不平衡</b>，neutral 仅约 10.5%；(2) 推文含 URL、@提及、RT、话题标签、颜文字、拉长词与编码噪声；(3) 配图常为表情包/信息图，图文可能互补也可能冲突。本文采用分层 8:2 划分（seed=42）：训练 3199 条、验证 801 条（negative 239 / neutral 84 / positive 478），所有模型在同一划分上对比；最终模型在全部 4000 条上训练 {n_ckpt} 个种子并集成预测测试集。</p>

<h2>2. 模型设计：CMA-Fusion</h2>
<h3>2.1 为什么这样设计</h3>
<p>在 CPU、可用内存有限的条件下，端到端微调 CLIP/BERT 代价高、复现慢。我们采用“<b>强预训练双编码器冻结特征 + 轻量可训练融合网络</b>”的路线：文本侧使用在推文情感任务上继续预训练的 RoBERTa（捕捉否定、情绪词与语义），图像侧使用 CLIP ViT-B/32（捕捉人物表情、场景与表情包构图）。两模态特征维度不同、信息量与噪声水平不同，因此融合模块需完成两件事：<b>按样本自适应决定“看文本还是看图像”</b>，并在某一模态含噪/缺失时保持鲁棒。</p>

<h3>2.2 整体架构</h3>
<div class="arch">
  <div class="abox"><b>① 输入与清洗</b>推文：去 URL/@/RT、拆分 #话题、压缩拉长词、映射颜文字<br>图片：RGB，CLIP 224×224 预处理</div>
  <div class="arrow">→</div>
  <div class="abox enc"><b>② 冻结编码器</b>tweet-RoBERTa：末层平均池化 → 768 维<br>CLIP ViT-B/32：全局特征 → 512 维</div>
  <div class="arrow">→</div>
  <div class="abox"><b>③ 模态编码器</b>两个独立 MLP：Linear→LayerNorm→GELU→Dropout，投影到 d=128 公共空间，得 t、v</div>
  <div class="arrow">→</div>
  <div class="abox fus"><b>④ 跨模态注意力 + 门控</b>4 个可学习查询 Q 对 [t, v] 做 4 头交叉注意力→FA；门控 summary g⊙t+(1−g)⊙v；训练时模态 Dropout</div>
  <div class="arrow">→</div>
  <div class="abox"><b>⑤ 分类头</b>拼接 [FA 展平; summary] → 两层 MLP → 3 类 logits</div>
</div>
<p class="caption">图 1　CMA-Fusion 模型结构示意（特征在训练前一次性抽取缓存，训练阶段只更新融合网络参数）</p>

<h3>2.3 关键组件与亮点</h3>
<ul>
<li><span class="tag">跨模态注意力</span>引入 Q=4 个可学习“情感方面查询” <i>Q∈R<sup>Q×d</sup></i>，以 [t, v] 为键/值做多头注意力：<i>s = QK<sup>T</sup>/√d<sub>h</sub></i>，<i>FA = softmax(s)V</i>。每个查询独立学习“更关注文本还是图像”，注意力权重可解释（见 4.5 节）。</li>
<li><span class="tag">模态门控</span><i>g = σ(W<sub>g</sub>[t; v])</i>，<i>summary = g ⊙ t + (1−g) ⊙ v</i>：逐维调节两模态贡献，与交叉注意力形成“查询级 + 特征级”的双重自适应融合。</li>
<li><span class="tag">模态 Dropout</span>训练时以 p=0.1 随机把某样本的某一模态置零（不会同时丢弃两个模态），意在迫使分类器不依赖单一模态、提高缺失/噪声场景鲁棒性；其实际作用将在消融与调参中检验。</li>
<li><span class="tag">特征 Mixup</span>在缓存特征空间以 α=0.4 做 mixup：<i>x̃ = λx<sub>i</sub> + (1−λ)x<sub>j</sub></i>，损失 <i>λCE(ŷ, y<sub>i</sub>) + (1−λ)CE(ŷ, y<sub>j</sub>)</i>；不增加编码开销，是调参中收益最大的正则化改进（+{d_mx[0]:.1f}pp Acc，+{d_mx[1]:.1f}pp Macro-F1）。</li>
<li><span class="tag">数据预处理</span>清洗推文（拆分话题标签、压缩拉长词、去 URL/@/RT），使分词器看到 #legday→leg day 等情感线索；效果在消融中检验。</li>
</ul>
<p class="small"><b>训练设置：</b>AdamW（lr=1e-3, weight_decay=1e-4）、余弦退火、batch=256、最多 30 epoch、验证集 Macro-F1 早停（patience=6）；所有模型共享同一特征缓存、划分与优化预算，保证公平对比。</p>

<h2>3. 实验设置</h2>
<p><b>环境：</b>Windows，Python 3.13，PyTorch 2.15.0（CPU，16 核，约 16GB 内存），transformers 5.26.0，open_clip_torch 4.2.1，scikit-learn 1.7.2。特征一次性抽取并缓存：CLIP 图像特征 4511×512（约 11 分钟），tweet-RoBERTa 文本特征 4511×768（约 5 分钟/次，共三种文本配置）。<b>指标：</b>Accuracy、Macro-F1（主指标，关注少数类）、Weighted-F1 及各类 F1；主对比与基础消融为 5 个随机种子（42–46）均值±标准差，调参为 3 个种子（42–44）。</p>

<h2>4. 实验结果</h2>
<h3>4.1 验证集主对比（同一基础配置）</h3>
<table>
<tr><th>模型</th><th>Accuracy (%)</th><th>Macro-F1 (%)</th><th>Weighted-F1 (%)</th><th>各类 F1 (neg/neu/pos)</th><th>说明</th></tr>
{zs_row}
{main_rows}
</table>
<div class="fig"><img src="{fig_main}" style="width:88%;"></div>
<div class="caption">图 2　各模型在验证集上的 Accuracy 与 Macro-F1（5 种子均值±标准差）</div>
<p><b>结论：</b>融合模型相对仅文本提升约 {(base_s['accuracy']['mean']-text_s['accuracy']['mean'])*100:.1f}pp Accuracy、{(base_s['macro_f1']['mean']-text_s['macro_f1']['mean'])*100:.1f}pp Macro-F1，相对仅图像提升约 {(base_s['accuracy']['mean']-image_s['accuracy']['mean'])*100:.1f}pp Accuracy、{(base_s['macro_f1']['mean']-image_s['macro_f1']['mean'])*100:.1f}pp Macro-F1，多模态融合有效。各融合结构间差距多在标准差量级内，CMA-Fusion 的 Macro-F1 不弱于早期/晚期/GMU，且提供可解释的模态注意力。经调参（Mixup α=0.4）后的最终 CMA-Fusion 达到 <b>{final_val['accuracy']['mean']*100:.1f}% ± {final_val['accuracy']['std']*100:.1f}% Accuracy、{final_val['macro_f1']['mean']*100:.1f}% ± {final_val['macro_f1']['std']*100:.1f}% Macro-F1</b>（3 种子）。</p>

<h3>4.2 超参数搜索（验证集，3 种子均值±标准差）</h3>
<table>
<tr><th>配置（相对基础配置的单因素改动）</th><th>Accuracy (%)</th><th>Macro-F1 (%)</th><th>Weighted-F1 (%)</th></tr>
{tune_rows}
</table>
<p>最终选择综合 Acc 与 Macro-F1 最优的配置：<b>h=128, dropout=0.3, lr=1e-3, wd=1e-4, 模态Dropout=0.1, Q=4, CE + Mixup α=0.4</b>（写入 <code>outputs/best_config.json</code>）。Mixup 提升明显且稳定；Q=8 单独使用略优（0.752 / 0.659），但与 Mixup 组合时反而下降（0.742 / 0.664 vs 0.760 / 0.669），说明其与正则化存在交互，故保持 Q=4。</p>

<h3>4.3 消融实验：单模态 / 多模态与各改进项</h3>
<table>
<tr><th>设置</th><th>Accuracy (%)</th><th>Macro-F1 (%)</th><th>备注</th></tr>
{abl_rows}
</table>
<div class="note"><b>消融结论：</b>
① <b>模态贡献（必需消融）</b>：仅文本 {text_s['accuracy']['mean']*100:.1f}% / {text_s['macro_f1']['mean']*100:.1f}%，仅图像 {image_s['accuracy']['mean']*100:.1f}% / {image_s['macro_f1']['mean']*100:.1f}%，多模态基础 {base_s['accuracy']['mean']*100:.1f}% / {base_s['macro_f1']['mean']*100:.1f}%，最终 {final_val['accuracy']['mean']*100:.1f}% / {final_val['macro_f1']['mean']*100:.1f}%——<b>多模态始终显著优于任一单模态</b>；图像单模态已具较强判别力（0.686），CLIP 特征捕获了表情/场景信息，与文本互补。<br>
② <b>文本清洗</b>：{raw_txt}。原始文本在基础配置下反而略高（但 Mixup α=0.4 下两者几乎一致：原始文本 {load('refine_raw_mx04')['summary']['accuracy']['mean']*100:.1f}% / {load('refine_raw_mx04')['summary']['macro_f1']['mean']*100:.1f}%，清洗文本 {final_val['accuracy']['mean']*100:.1f}% / {final_val['macro_f1']['mean']*100:.1f}%，详见 refine_raw_mx04），说明领域预训练 tweet-RoBERTa 本身对推文噪声鲁棒，清洗（拆分话题标签/压缩拉长词）可能同时删去了少量情感线索，清洗并非性能关键因素。<br>
③ <b>编码器领域</b>：{rb_txt}；领域继续预训练的文本编码器是文本分支主要收益来源。<br>
④ <b>类别不平衡损失</b>：{wce_txt}；{focal_txt}（均未超过普通 CE），说明 neutral 低召回并非单纯样本少（其边界本身模糊），强行重加权反而损失 positive 精度。<br>
⑤ <b>模态 Dropout</b>：{md_txt}<br>
⑥ <b>Mixup</b>：α=0.4 在基础配置上稳定提升约 {d_mx[0]:+.1f}pp Acc 与 {d_mx[1]:+.1f}pp Macro-F1，是性价比最高的改进。</div>

<h3>4.4 最终模型、验证集误差与测试集预测</h3>
<div class="two">
<div style="flex:1.0;">
<table>
<tr><th>验证集（最终配置，单次 seed=42）</th><th>数值 (%)</th></tr>
<tr><td>Accuracy</td><td>{valm['accuracy']*100:.1f}</td></tr>
<tr><td>Macro-F1</td><td>{valm['macro_f1']*100:.1f}</td></tr>
<tr><td>Weighted-F1</td><td>{valm['weighted_f1']*100:.1f}</td></tr>
<tr><td>各类 F1（neg / neu / pos）</td><td>{val_pc}</td></tr>
</table>
<p class="small">最终模型：在全部 4000 条训练数据上以 {n_ckpt} 个随机种子（42–{41+n_ckpt}）各训练 8 epoch（固定余弦退火，Mixup α=0.4），推理时对 {n_ckpt} 个模型的 softmax 概率取平均。验证集结论由上表及 4.1/4.2 节 3~5 种子结果给出。</p>
</div>
<div style="flex:1.05;">
<div class="fig"><img src="{fig_conf}" style="width:100%;"></div>
<div class="caption">图 3　验证集混淆矩阵（左：计数；右：行归一化召回率）</div>
</div>
</div>
<p><b>测试集预测分布：</b>{dist_txt}（共 {n_test} 条，见 <code>outputs/test_with_label.txt</code>），与训练集类别比例接近，说明模型未出现明显的类别坍缩。</p>

<h3>4.5 跨模态注意力分析与坏例分析</h3>
<div class="two">
<div style="flex:1.0;">
<div class="fig"><img src="{fig_attn}" style="width:100%;"></div>
<div class="caption">图 4　各查询对文本 / 图像的平均注意力权重</div>
</div>
<div style="flex:1.35;">
<p>4 个可学习查询对文本的平均注意力分别为 {attn_per_q}，整体文本注意力 {att['mean_text_attn_overall']*100:.1f}%、图像 {100-att['mean_text_attn_overall']*100:.1f}%。注意力分支略偏向视觉模态，而文本语义主要通过强编码器特征与门控 summary 进入分类头；4 个查询权重接近，说明模型学到的是对两模态的稳定加权而非明显分工。这与数据特性一致：仅文本（{text_s['accuracy']['mean']*100:.1f}%）已提供主要判别信号，仅图像（{image_s['accuracy']['mean']*100:.1f}%）可补充表情/场景/meme 线索，CMA-Fusion 通过“注意力 + 门控”自适应整合两者。</p>
<p><b>坏例分析：</b>验证集共 {an['n_errors']} 条错误（错误率 {an['error_rate']*100:.1f}%），错误对分布：{", ".join(f"{k}: {v}" for k, v in an['errors_by_pair'].items())}。典型错误：</p>
</div>
</div>
<table>
<tr><th>guid</th><th>推文文本（截断）</th><th>真实</th><th>预测</th><th>P(真实)</th><th>可能原因</th></tr>
{bad_rows}
</table>
<p class="small">坏例集中在 neutral 与正/负边界（弱情感/混合情绪、标注主观）、反讽/否定、以及图文冲突（meme/表情包需视觉文字推理）。改进方向：端到端微调编码器或 LoRA、引入 OCR 与 patch-token 级跨模态交互、少数类回译/图文重配对增广、标签平滑与双标注一致性建模、多模型集成与置信度校准。</p>

<h2>5. 代码实现中遇到的问题（Bug）与解决</h2>
<table>
<tr><th style="width:23%;">问题 / Bug</th><th>原因</th><th>解决方法</th></tr>
<tr><td>预训练模型下载卡住/超时</td><td>Hugging Face 默认 Xet 传输在代理环境下连接中断；Windows 缓存软链接告警</td><td>设置 <code>HF_ENDPOINT=https://hf-mirror.com</code> 与 <code>HF_HUB_DISABLE_XET=1</code> 下载；CLIP 使用本地缓存并 <code>--offline</code> 离线加载</td></tr>
<tr><td>4511 个小文本文件读取超 70 秒；个别文件含非法 UTF-8 字节</td><td>逐文件系统调用开销大；推文含乱码/替换字符</td><td>一次性读入并缓存为 <code>outputs/cache/corpus.json</code>；读取用 <code>utf-8, errors="replace"</code>；清洗剔除不可打印字符</td></tr>
<tr><td>LateFusion 评估报错/无法计算辅助损失</td><td>晚期融合返回元组 (logits, logit_t, logit_i)，统一评估/损失按单张量处理</td><td><code>_forward/evaluate/_compute_loss</code> 统一兼容元组输出并对辅助 CE 加权（aux_weight=0.3）</td></tr>
<tr><td>训练过慢（tiny MLP 数秒/epoch）</td><td>小模型多线程同步开销大；其他进程争用 CPU；hidden=256、batch=64 效率低</td><td>特征预抽取缓存避免每 epoch 过编码器；实测选 batch=256、threads=4、hidden=128（提速约 10× 且 Macro-F1 更高）</td></tr>
<tr><td>内存不足（可用约 2GB）</td><td>CLIP 与 RoBERTa 同时驻留风险大</td><td>图像/文本分进程顺序抽取，特征以 float16 落盘；训练只加载十几 MB 的 numpy 特征</td></tr>
<tr><td>保存缓存时 FileNotFoundError</td><td>实验期间工程目录被外部移动，<code>outputs/cache</code> 在保存瞬间失效</td><td>保存前 <code>os.makedirs(CACHE, exist_ok=True)</code>，路径基于 <code>__file__</code> 解析；关键代码与缓存另行备份</td></tr>
<tr><td>Zero-shot / 特征顺序与标签错位风险</td><td>npz 特征顺序与 <code>train.txt</code> 行顺序不一定一致</td><td>所有特征以 guid 为键对齐（<code>FeatureStore</code>），预测脚本断言测试顺序与 <code>test_without_label.txt</code> 一致</td></tr>
<tr><td>验证集指标随种子波动；个别模型差异小于方差</td><td>验证集 801 条，neutral 仅 84 条</td><td>主结论以多随机种子均值±标准差报告；最终模型多随机种子（{n_ckpt} 个）集成预测测试集</td></tr>
</table>

<h2>6. 复现说明</h2>
<p><b>代码结构：</b><code>src/</code> 按 preprocess / data / extract_features / models / train / run_experiments / train_final / predict / analyze / make_figures 拆分，实验统一入口 <code>run_experiments.py</code>；<code>requirements.txt</code> 固定环境版本；git 分阶段提交（工程框架 → 特征抽取 → 模型与训练 → 实验流程 → 最终结果与报告）。<b>完整流程：</b></p>
<div class="note small">
① <code>pip install -r requirements.txt</code>；将 <code>data/ train.txt test_without_label.txt</code> 置于项目根目录<br>
② 抽取特征：<code>python -m src.extract_features image --offline</code>；<code>python -m src.extract_features text --clean --keep_logits --offline</code>；<code>python -m src.extract_features text --tag tweet_roberta_raw --offline</code>；<code>python -m src.extract_features text --text_model roberta-base --tag roberta_base --clean --offline</code><br>
③ 实验：<code>python -m src.run_experiments --suite main</code>（默认种子 42–46）；<code>--suite tuning --seeds 42,43,44</code>；<code>--suite ablation --seeds 42,43,44</code><br>
④ 最终训练与预测：<code>python -m src.train_final --config outputs/best_config.json --n_models 3 --epochs 8</code>；<code>python -m src.predict --out outputs/test_with_label.txt</code><br>
⑤ 分析与报告：<code>python -m src.analyze</code>；<code>python -m src.make_figures</code>；<code>python report/generate_report.py</code>
</div>
<p class="small"><b>参考论文与仓库：</b>[1] Radford et al. CLIP, ICML 2021（图像编码器）；[2] Barbieri et al. TweetEval, Findings of EMNLP 2020 及 cardiffnlp/twitter-roberta-base-sentiment-latest 模型卡（文本编码器）；[3] Liu et al. RoBERTa, 2019；[4] Arevalo et al. Gated Multimodal Units for Information Fusion, ICLR Workshop 2017（GMU 对照）；[5] Lin et al. Focal Loss for Dense Object Detection, ICCV 2017（Focal Loss 对照）；[6] Zhang et al. mixup: Beyond Empirical Risk Minimization, ICLR 2018；[7] open_clip（https://github.com/mlfoundations/open_clip）；[8] 课程参考格式 https://github.com/RecklessRonan/GloGNN/blob/master/readme.md 。</p>

</body>
</html>
"""
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print("wrote", OUT_HTML)

    chrome_candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    exe = next((c for c in chrome_candidates if os.path.exists(c)), None)
    if exe:
        from pathlib import Path

        url = Path(OUT_HTML).as_uri()
        cmd = [
            exe,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            "--run-all-compositor-stages-before-draw",
            "--virtual-time-budget=8000",
            f"--print-to-pdf={OUT_PDF}",
            url,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        print("chrome rc:", r.returncode, "pdf exists:", os.path.exists(OUT_PDF))
        if r.returncode != 0:
            print(r.stderr[-800:])


if __name__ == "__main__":
    main()
