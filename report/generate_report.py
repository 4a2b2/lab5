"""Generate the Chinese lab report (report/report.html -> report/report.pdf)
directly from experiment result JSON files so that every number is in sync.
"""
import base64
import csv
import json
import os
import subprocess
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "outputs", "results")
FIG = os.path.join(ROOT, "report", "figures")
OUT_HTML = os.path.join(ROOT, "report", "report.html")
OUT_PDF = os.path.join(ROOT, "report", "report.pdf")

# 报告第一页展示的 GitHub 仓库地址（也可用环境变量 GITHUB_URL 覆盖）
GITHUB_URL = os.environ.get("GITHUB_URL", "https://github.com/4a2b2/lab5")
STUDENT = os.environ.get("STUDENT_INFO", "学号：10242140474　姓名：乔奕博")
DATE = os.environ.get("REPORT_DATE", time.strftime("%Y-%m-%d"))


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
    n_seeds_main = len(load("cma").get("seeds", [42, 43, 44, 45, 46])) if exists("cma") else 5
    n_seeds_tune = len(load("tune_base_h128").get("seeds", [42, 43, 44])) if exists("tune_base_h128") else 3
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
        ("仅文本（tweet-RoBERTa 特征）", "text_only", f"{n_seeds_main} 种子"),
        ("仅图像（CLIP 特征）", "image_only", f"{n_seeds_main} 种子"),
        ("多模态 CMA-Fusion（基础配置）", "cma", f"{n_seeds_main} 种子"),
        ("多模态 CMA-Fusion（去模态 Dropout）", "cma_nomd", f"{n_seeds_main} 种子"),
        ("原始文本输入（不清洗）", "abl_text_raw", "同基础配置"),
        ("清洗后文本输入", "cma", "基准"),
        ("通用领域 roberta-base 编码器", "abl_encoder_roberta_base", "同基础配置"),
        ("推文领域 tweet-RoBERTa 编码器", "cma", "基准"),
        ("类别加权 CrossEntropy", "abl_loss_weighted_ce", "同基础配置"),
        ("Focal Loss (γ=2)", "abl_loss_focal", "同基础配置"),
        ("CMA-Fusion + Mixup α=0.2（清洗文本）", "tune_mixup0.2", f"{n_seeds_tune} 种子"),
        ("CMA-Fusion + Mixup α=0.4（原始文本）", "refine_raw_mx04", f"{n_seeds_tune} 种子"),
        ("CMA-Fusion + Mixup α=0.4（仅神经网络，验证集）", "tune_mixup0.4", f"{n_seeds_tune} 种子均值"),
        ("CMA-Fusion + Mixup α=0.4 + kNN 检索混合（最终，验证集）", "final_cma_knn_val", "最终集成，验证集"),
        ("最终集成（clean/raw/early + EMA）+ kNN（5 折 OOF）", "oof_final" if exists("oof_final") else "oof_cma_knn", "每折多种子，kNN 索引隔离"),
    ]
    abl_rows = ""
    for lbl, key, note in abl_items:
        if not exists(key):
            continue
        if key in ("oof_cma_knn", "oof_final"):
            s = load(key)["overall"]
            cell = f"{s['accuracy']*100:.1f} / {s['macro_f1']*100:.1f}"
        else:
            s = load(key)["summary"]
            cell = None
        cls = ' class="hl"' if key == "final_cma_knn_val" else ""
        if cell is None:
            abl_rows += (
                f"<tr{cls}><td>{lbl}</td><td>{pm(s,'accuracy')}</td><td>{pm(s,'macro_f1')}</td>"
                f"<td>{note}</td></tr>"
            )
        else:
            abl_rows += f"<tr{cls}><td>{lbl}</td><td>{cell}</td><td>{note}</td></tr>"

    # ---------- dynamic dataset / split / seed statistics ----------
    corpus = json.load(open(os.path.join(ROOT, "outputs", "cache", "corpus.json"), encoding="utf-8"))
    train_rows = corpus["train"]
    test_rows = corpus["test"]
    n_train = len(train_rows)
    n_test_split = len(test_rows)
    train_label_counts = {c: sum(1 for r in train_rows if r["label"] == i)
                          for i, c in enumerate(["negative", "neutral", "positive"])}
    labels_all = np.array([r["label"] for r in train_rows])
    split_path = os.path.join(ROOT, "outputs", "splits", "split_seed42.json")
    split_info = json.load(open(split_path, encoding="utf-8")) if os.path.exists(split_path) else {}
    val_guids_split = set(split_info.get("val_guids", []))
    val_mask = np.array([r["guid"] in val_guids_split for r in train_rows])
    n_tr_split = int((~val_mask).sum())
    n_va_split = int(val_mask.sum())
    val_label_counts = {c: int(((labels_all == i) & val_mask).sum())
                        for i, c in enumerate(["negative", "neutral", "positive"])}
    data_dir = os.path.join(ROOT, "data")
    n_data_pairs = len([f for f in os.listdir(data_dir) if f.endswith(".jpg")]) if os.path.isdir(data_dir) else 0
    n_unused = max(0, n_data_pairs - n_train - n_test_split)
    final = load("final_cma_knn_val")
    oof = load("oof_final") if exists("oof_final") else load("oof_cma_knn")
    n_ckpt = len([f for f in os.listdir(os.path.join(ROOT, "outputs", "checkpoints")) if f.endswith(".pt")]) if os.path.isdir(os.path.join(ROOT, "outputs", "checkpoints")) else 0
    final_cfg = final.get("config", {}) if isinstance(final, dict) else {}
    if "seeds" in final:
        n_final_seeds = len(final["seeds"])
        final_seed_lo, final_seed_hi = min(final["seeds"]), max(final["seeds"])
    else:
        n_final_seeds, final_seed_lo, final_seed_hi = n_ckpt, 42, 41 + n_ckpt
    fc_path = os.path.join(ROOT, "outputs", "checkpoints", "final_config.json")
    final_epochs = json.load(open(fc_path, encoding="utf-8")).get("epochs", 8) if os.path.exists(fc_path) else 8
    # (seed counts defined above for main/tuning tables)
    knn_grid = load("knn_grid_oof") if exists("knn_grid_oof") else None

    final_val = final["summary"]
    final_neural = final["summary_neural"]
    n_oof_seeds = len(oof.get("seeds", [42, 43]))
    n_oof_splits = oof.get("n_splits", 5)
    base_s = load("cma")["summary"]
    text_s = load("text_only")["summary"]
    image_s = load("image_only")["summary"]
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

    def acc_f1_txt(key):
        if not exists(key):
            return "—"
        s = load(key)["summary"]
        return f"{s['accuracy']['mean']:.3f} / {s['macro_f1']['mean']:.3f}"

    q8_txt = acc_f1_txt("tune_q8")
    mx_q8_txt = acc_f1_txt("refine_mx04_q8")
    mx_txt = acc_f1_txt("tune_mixup0.4")
    if all(exists(k) for k in ("refine_mx04_q8", "tune_mixup0.4", "tune_q8")):
        q8_note = (f"Q=8 单独使用略优（{q8_txt}），但与 Mixup 组合时反而下降"
                   f"（{mx_q8_txt} vs {mx_txt}），说明其与正则化存在交互，故保持 Q=4。")
    else:
        q8_note = "Q=8 与 Mixup 的组合未超过 Q=4，故保持 Q=4。"
    if knn_grid:
        grid_lo = knn_grid["grid_accuracy_min"] * 100
        grid_hi = knn_grid["grid_accuracy_max"] * 100
        fixed_mid = knn_grid["fixed_plateau_middle"]["accuracy"] * 100
        lofo = knn_grid["lofo_selection_accuracy"] * 100
        grid_txt = (f"OOF Accuracy 在 {grid_lo:.1f}%–{grid_hi:.1f}% 之间；固定取平台中部超参数为 "
                    f"{fixed_mid:.1f}%，按折不参与选参的 leave-one-fold-out 保守估计为 {lofo:.1f}%")
        grid_short = f"{grid_lo:.1f}%–{grid_hi:.1f}%"
        lofo_short = f"{lofo:.1f}%"
    else:
        grid_txt = "OOF Accuracy 对超参数变化不敏感"
        grid_short = "较宽平台"
        lofo_short = "—"

    md_vals = [load(k)["summary"]["accuracy"]["mean"] for k in
               ["tune_md0.0", "tune_md0.05", "tune_base_h128", "tune_md0.2", "tune_md0.3"] if exists(k)]
    md_keys = [k for k in ["tune_md0.0", "tune_md0.05", "tune_base_h128", "tune_md0.2", "tune_md0.3"] if exists(k)]
    md_best_k = md_keys[int(np.argmax(md_vals))] if md_vals else "tune_base_h128"
    md_best_note = {"tune_md0.0": "p=0.0", "tune_md0.05": "p=0.05", "tune_base_h128": "p=0.1",
                    "tune_md0.2": "p=0.2", "tune_md0.3": "p=0.3"}.get(md_best_k, md_best_k)
    md_txt = (
        f"基础配置下加入模态 Dropout 使 Accuracy 变化 {d_md:+.1f}pp、Macro-F1 变化 "
        f"{(load('cma')['summary']['macro_f1']['mean']-load('cma_nomd')['summary']['macro_f1']['mean'])*100:+.1f}pp（在本数据集上收益不明显）；"
        "调参中 p=0.0/0.05/0.1/0.2/0.3 的 Acc 分别为 "
        + " / ".join(f"{load(k)['summary']['accuracy']['mean']*100:.1f}%" for k in md_keys)
        + f"，其中 {md_best_note} 的 Acc 最高（{max(md_vals)*100:.1f}%），但其单独贡献有限，故综合 Acc 与 Macro-F1 折中取 p=0.1 作为正则项。"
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

    # dynamic final-ensemble description (members / weights / epochs)
    members_list = final.get("members") or []
    if members_list:
        member_txt = "、".join(
            f"{m['name']}×{m['n_models']}（权重 {m['weight']:.2f}）" for m in members_list
        )
        n_final_models = int(sum(m["n_models"] for m in members_list))
    else:
        member_txt = f"CMA-Fusion×{n_ckpt}"
        n_final_models = n_ckpt
    att_list = att.get("mean_text_attn_per_query", [])
    n_queries_att = len(att_list) or int(final_cfg.get("num_queries", 4))
    att_overall = float(att.get("mean_text_attn_overall", 0.5))
    att_bias = "偏向视觉模态" if att_overall < 0.5 else "偏向文本模态"
    att_spread = (max(att_list) - min(att_list)) if att_list else 0.0
    att_pattern = "各查询权重接近，说明模型学到的是对两模态的稳定加权而非明显分工" if att_spread < 0.08 \
        else "不同查询权重存在差异，呈现一定的模态分工"
    err_seed_txt = f"{n_oof_seeds} 种子" if "seeds" in oof else ""
    oof_stable_cnt = sum(1 for f in oof["per_fold"] if f["accuracy_blend"] >= f["accuracy_neural"])
    nested_oof_txt = (
        f"更严格的嵌套早停 OOF 估计为 {load('opt_nested')['overall']['accuracy']*100:.1f}% Acc（见 4.6 节）。"
        if exists("opt_nested") else ""
    )

    # ---------- optimisation experiments summary (section 4.6) ----------
    opt_section = ""
    scr = {}
    screen_opt_path = os.path.join(RESULTS, "screen_opt.json")
    if os.path.exists(screen_opt_path):
        scr = json.load(open(screen_opt_path, encoding="utf-8"))
        label_map = {
            "baseline": "基线 CMA-Fusion（Mixup α=0.4）",
            "tokens_res": "token 级注意力池化（含 mean 残差）",
            "tokens_nomean": "token 级注意力池化（纯学习池化）",
            "ema98": "权重 EMA（decay=0.98）",
            "clean_drop": "重复冲突标签：整组删除",
            "clean_relabel": "重复冲突标签：按多数重标",
            "loss_sce": "对称交叉熵 SCE",
            "loss_gce": "广义交叉熵 GCE",
            "loss_bootstrap": "Bootstrapping 损失（β=0.8）",
            "aug_flip": "训练期加入水平翻转图像特征",
            "aug_crop": "训练期加入随机裁剪图像特征",
            "aug_jitter": "训练期加入亮度/色彩抖动特征",
            "polar_two_stage": "两阶段分层分类（neutral vs 非 neutral + 正负极性）",
            "polar_aux01": "多任务极性辅助头（λ=0.1）",
            "polar_aux03": "多任务极性辅助头（λ=0.3）",
            "polar_aux05": "多任务极性辅助头（λ=0.5）",
        }
        rows = ""
        for k, lbl in label_map.items():
            if k not in scr:
                continue
            r = scr[k]
            cl = ' class="hl"' if k == "baseline" else ""
            rows += (
                f"<tr{cl}><td>{lbl}</td><td>{r['acc_mean']*100:.1f} ± {r['acc_std']*100:.1f}</td>"
                f"<td>{r['f1_mean']*100:.1f} ± {r['f1_std']*100:.1f}</td></tr>"
            )
        opt_section += (
            "<h3>4.6 优化方向验证（验证集筛选 + 5 折 OOF 复核）</h3>"
            "<p>围绕准确率瓶颈，我们额外验证了另一批优化方向（均以同一 8:2 划分、2 个随机种子 42/43 做先行筛选；"
            "关键决策再以固定轮次、不触碰验证折的 5 折 OOF 复核）。</p>"
            "<table><tr><th>候选改进（验证集，2 种子均值±标准差）</th><th>Accuracy (%)</th><th>Macro-F1 (%)</th></tr>"
            + rows + "</table>"
        )
    # fixed-epoch OOF sweep from individual oof_opt_fixed_ep* files
    ep_rows = []
    ep_summary = {}
    for ep in [4, 5, 6, 8, 10, 12]:
        nm = f"oof_opt_fixed_ep{ep}"
        if exists(nm):
            d = load(nm)
            ep_summary[ep] = d
            ep_rows.append((ep, d["overall_neural"]["accuracy"], d["overall_neural"]["macro_f1"],
                            d["overall"]["accuracy"], d["overall"]["macro_f1"]))
    if ep_rows:
        hl_ep = final_epochs if final_epochs else max(ep_rows, key=lambda r: (r[3], r[4]))[0]
        tbl = ""
        for ep, na, nf, ba, bf in ep_rows:
            cls = ' class="hl"' if ep == hl_ep else ""
            tbl += (
                f"<tr{cls}><td>{ep} epoch</td><td>{na*100:.1f}</td><td>{nf*100:.1f}</td>"
                f"<td>{ba*100:.1f}</td><td>{bf*100:.1f}</td></tr>"
            )
        opt_section += (
            f"<p><b>固定训练轮数（5 折 OOF，每折 2 种子，无早停、不触碰验证折）：</b>早期实验沿用的 8 epoch 并未在 OOF 上复核。"
            f"结果如下表：4–6 epoch 处于宽平台（差异在种子波动范围内），超过 6 epoch 后性能随轮次下降（过拟合）。"
            f"因此最终部署模型固定为 {hl_ep} epoch（平台中部）。</p>"
            "<table><tr><th>固定轮数</th><th>神经 OOF Acc (%)</th><th>神经 OOF Macro-F1 (%)</th>"
            "<th>+kNN OOF Acc (%)</th><th>+kNN OOF Macro-F1 (%)</th></tr>" + tbl + "</table>"
        )
    if exists("opt_nested"):
        nd = load("opt_nested")
        mc_ns = nd.get("mcnemar_neural_vs_blend", {})
        mc_txt = (
            f"McNemar 检验（神经分支 vs +kNN）：b/c = {mc_ns['b']}/{mc_ns['c']}，p = {mc_ns['pvalue']:.4f}。"
            if mc_ns else ""
        )
        opt_section += (
            f"<p><b>嵌套早停（更严格的评估）：</b>外层 5 折中，每折先在内层 8:2 划分上早停选 epoch，再在完整外层训练折上按该轮数重训并在外层验证折评估"
            f"（外层验证折不参与选模）。神经 OOF Accuracy = {nd['overall_neural']['accuracy']*100:.2f}%，"
            f"kNN 混合后 = {nd['overall']['accuracy']*100:.2f}%（Macro-F1 {nd['overall']['macro_f1']*100:.2f}%），"
            f"相对使用验证折早停的估计略低，说明原估计存在轻微乐观偏差；bootstrap 95% CI "
            f"[{nd['bootstrap_blend']['ci_low']*100:.1f}%, {nd['bootstrap_blend']['ci_high']*100:.1f}%]；{mc_txt}"
            f"这为报告提供了更保守、可复现的估计。</p>"
        )
    if exists("oof_ensemble"):
        ed = load("oof_ensemble")
        eq = ed["equal_blend"]
        eqk = ed.get("equal_plus_knn_0.45", {})
        ch = ed.get("chosen") or {}
        ch_b = ch.get("blend", {})
        ch_n = ch.get("neural", {})
        ch_w = ch.get("weights", ed["equal_weights"])
        tta_note = ""
        if exists("oof_opt_fixed_ep6") and exists("oof_opt_tta"):
            b6 = load("oof_opt_fixed_ep6")["overall"]
            tta = load("oof_opt_tta")["overall"]
            ag_txt = ""
            if "aug_flip" in scr and "baseline" in scr:
                ag_txt = (
                    f"训练期翻转增强在验证集筛选中未超过基线（{scr['aug_flip']['acc_mean']*100:.1f}% vs "
                    f"{scr['baseline']['acc_mean']*100:.1f}%）；"
                )
            tta_note = (
                ag_txt + f"推理期翻转 TTA 在 OOF 上无增益（固定 6 epoch 时 +kNN Acc "
                f"{b6['accuracy']*100:.2f}%→{tta['accuracy']*100:.2f}%，Macro-F1 "
                f"{b6['macro_f1']*100:.2f}%→{tta['macro_f1']*100:.2f}%），未启用；"
            )
        opt_section += (
            f"<p><b>集成多样性与 TTA：</b>OOF 上各单成员 Accuracy："
            + "，".join(f"{k} {v['accuracy']*100:.2f}%" for k, v in ed["individual"].items())
            + f"；等权神经集成 {eq['accuracy']*100:.2f}% / Macro-F1 {eq['macro_f1']*100:.2f}%，"
            + (f"与 kNN（w={ch.get('w_knn', 0.4):.2f}）混合后 <b>{ch_b.get('accuracy',0)*100:.2f}% / {ch_b.get('macro_f1',0)*100:.2f}%</b>"
               f"（纯神经 {ch_n.get('accuracy',0)*100:.2f}% / {ch_n.get('macro_f1',0)*100:.2f}%，权重 "
               f"{', '.join(f'{k}={v:.2f}' for k, v in ch_w.items() if v > 0)}）；" if ch_b else "")
            + f"kNN 超参 LOFO 选参保守估计 {lofo_short}。"
            + tta_note + "token 级注意力池化、重复冲突样本清洗、SCE/GCE/Bootstrapping 鲁棒损失与翻转/裁剪/抖动图像增强在验证集筛选中均未同时超过基线的 Acc 与 Macro-F1（其中 Bootstrapping 损失 Acc 持平、Macro-F1 略高，但固定轮数 OOF 上仅 Acc +0.2pp、Macro-F1 持平，见下文），均未纳入最终模型。"
            "最终集成成员与权重写入 <code>outputs/best_config.json</code>。"
            "文本侧 LoRA/解冻微调、更强图像编码器（ViT-L/14、SigLIP）与 OCR 第三路输入受限于 CPU 与离线环境成本较高，列为后续工作。</p>"
        )
    # --- retrieval space & temperature calibration (5-fold OOF, fixed epochs) ---
    if exists("oof_opt_knn_raw_w04"):
        kb = load("oof_opt_knn_raw_w04")
        kb_a, kb_f = kb["overall"]["accuracy"] * 100, kb["overall"]["macro_f1"] * 100
        knn_parts = [f"原始嵌入检索 {kb_a:.2f}% / {kb_f:.2f}%"]
        variant_keys = [("oof_opt_knn_hidden", "CMA 隐藏层特征检索"),
                        ("oof_opt_knn_lda", "Fisher-LDA 监督度量检索"),
                        ("oof_opt_knn_hidden_lda_avg", "两者概率平均")]
        best_var_acc = kb["overall"]["accuracy"]
        for key, lbl in variant_keys:
            if exists(key):
                d = load(key)
                knn_only = float(np.mean([f["accuracy_knn"] for f in d["per_fold"]])) * 100
                knn_parts.append(
                    f"{lbl} {d['overall']['accuracy']*100:.2f}% / {d['overall']['macro_f1']*100:.2f}%"
                    f"（kNN 单独 Acc {knn_only:.1f}%）"
                )
                best_var_acc = max(best_var_acc, d["overall"]["accuracy"])
        raw_knn_only = float(np.mean([f["accuracy_knn"] for f in kb["per_fold"]])) * 100
        hidden_note = ""
        if exists("oof_opt_knn_hidden"):
            hd = load("oof_opt_knn_hidden")
            h_knn_only = float(np.mean([f["accuracy_knn"] for f in hd["per_fold"]])) * 100
            hidden_note = (
                f"值得注意的是，CMA 隐藏层特征 kNN 单独 Accuracy 为 {h_knn_only:.1f}%，高于原始嵌入 kNN 单独的 "
                f"{raw_knn_only:.1f}%，但隐藏特征与神经分支同源、信息高度重叠，混合后反而降到 "
                f"{hd['overall']['accuracy']*100:.2f}%，故不适合与同源神经概率再叠加；"
            )
        ret_concl = (
            "检索变体均未超过原始嵌入检索与神经分支的混合结果，故保持原始嵌入检索空间"
            if best_var_acc <= kb["overall"]["accuracy"] + 1e-4 else
            "其中最高的检索变体也仅与基线持平或略高，差异在折与种子波动范围内，未替换部署的原始嵌入检索"
        )
        opt_section += (
            "<p><b>kNN 检索分支升级（固定 6 epoch、2 种子 5 折 OOF）：</b>"
            + "；".join(knn_parts) + "。" + hidden_note + ret_concl
            + "（检索变体仅改变 kNN 索引/查询特征，神经分支与折划分完全一致）。</p>"
        )
        if exists("oof_opt_temp_cal"):
            td = load("oof_opt_temp_cal")
            ts = [x["temperature"] for x in td.get("temperatures", [])]
            t_mean = float(np.mean(ts)) if ts else 1.0
            t_lo = float(np.min(ts)) if ts else 1.0
            t_hi = float(np.max(ts)) if ts else 1.0
            temp_blend_acc = td["overall"]["accuracy"] * 100
            temp_blend_f1 = td["overall"]["macro_f1"] * 100
            temp_concl = (
                "温度校准不改变神经分支 argmax，混合后准确率略高于未校准基线，但幅度有限，部署仍采用未校准概率"
                if td["overall"]["accuracy"] > kb["overall"]["accuracy"] + 1e-4 else
                "温度校准不改变神经分支 argmax，混合后准确率未超过未校准基线（Macro-F1 亦无实质变化），故不引入"
            )
            opt_section += (
                f"<p><b>模型级温度校准：</b>为避免泄漏，每折在训练折内部再划 8:2 拟合温度 T（5 折 T 范围 "
                f"{t_lo:.2f}–{t_hi:.2f}，均值 {t_mean:.2f}），再作用到外层验证折的神经概率。校准使神经分支 NLL "
                f"{td.get('nll_raw', 0):.3f}→{td.get('nll_cal', 0):.3f}、ECE {td.get('ece_raw', 0):.3f}→{td.get('ece_cal', 0):.3f}；"
                f"与原始 kNN 混合（w={td['knn']['knn_weight']:.2f}）后 Acc {temp_blend_acc:.2f}% / Macro-F1 {temp_blend_f1:.2f}%"
                f"（未校准基线 {kb_a:.2f}% / {kb_f:.2f}%）。{temp_concl}。</p>"
            )
    # --- cosine floor / SWA / bootstrapping loss ---
    extra_keys = [("oof_opt_minlr0", "余弦退火下限 min_lr=0"),
                  ("oof_opt_minlr1e4", "余弦退火下限 min_lr=1e-4"),
                  ("oof_opt_swa", "末 3 个 epoch 的 SWA 权重平均"),
                  ("oof_opt_bootstrap", "Bootstrapping 损失（β=0.8）")]
    extra_items = []
    for key, lbl in extra_keys:
        if exists(key):
            d = load(key)
            extra_items.append(
                f"{lbl} {d['overall']['accuracy']*100:.2f}% / {d['overall']['macro_f1']*100:.2f}%"
            )
    if extra_items and exists("oof_opt_knn_raw_w04"):
        base_ref = load("oof_opt_knn_raw_w04")["overall"]
        extra_vals = [load(k)["overall"]["accuracy"] for k, _ in extra_keys if exists(k)]
        extra_concl = (
            "各候选均未超过基线，因此保持 min_lr=1e-5、不启用 SWA、损失保持普通 CE。"
            if max(extra_vals) <= base_ref["accuracy"] + 1e-4 else
            "其中仅个别候选 Acc 略高（≤0.2pp）而 Macro-F1 未同步提升，差异在折与种子波动范围内，保持现有配置（min_lr=1e-5、不启用 SWA、CE 损失）。"
        )
        opt_section += (
            f"<p><b>其余流程项（固定 6 epoch、2 种子 5 折 OOF，基线 {base_ref['accuracy']*100:.2f}% / {base_ref['macro_f1']*100:.2f}%）：</b>"
            + "；".join(extra_items) + "。" + extra_concl + "</p>"
        )
    # --- confident learning / low-confidence screening (nested OOF) ---
    if exists("oof_opt_knn_raw_w04") and exists("oof_opt_cl_conf_clean"):
        base_ref2 = load("oof_opt_knn_raw_w04")["overall"]
        cl_items = []
        for key, lbl in [("oof_opt_cl_conf_clean", "高置信冲突重复样本删除"),
                         ("oof_opt_cl_conf_relabel", "高置信冲突重复样本按多数重标"),
                         ("oof_opt_cl_lowconf_drop", "全局低置信样本删除（p_true<0.5）")]:
            if not exists(key):
                continue
            d = load(key)
            cnt = d.get("clean_counts", [])
            dropped = int(sum(c.get("dropped", 0) for c in cnt))
            relabeled = int(sum(c.get("relabeled", 0) for c in cnt))
            if "relabel" in key:
                stat = f"每折重标 {relabeled / max(len(cnt), 1):.0f} 条，共 {relabeled} 条"
            else:
                stat = f"每折删除 {dropped / max(len(cnt), 1):.0f} 条，共 {dropped} 条"
            cl_items.append(
                f"{lbl} {d['overall']['accuracy']*100:.2f}% / {d['overall']['macro_f1']*100:.2f}%（{stat}）"
            )
        cl_best = max(load(k)["overall"]["accuracy"] for k, _ in
                      [("oof_opt_cl_conf_clean", 0), ("oof_opt_cl_conf_relabel", 0), ("oof_opt_cl_lowconf_drop", 0)]
                      if exists(k))
        cl_concl = (
            "各清洗策略均未超过不清洗基线（准确率与 Macro-F1 均下降），故不执行 confident learning 清洗"
            if cl_best <= base_ref2["accuracy"] + 1e-4 else
            "个别策略与基线持平或略高，但差异不足以抵消复杂度与分布偏移风险，故不执行 confident learning 清洗"
        )
        opt_section += (
            "<p><b>Confident learning / 低置信筛查（嵌套式 OOF，阈值 0.5）：</b>"
            "每折先在外层训练折内部再做 4 折 OOF 得到训练样本置信度（外层验证折不参与），"
            "据此清洗外层训练折（kNN 索引同步清洗、重标时同步更新标签），再训练 2 种子模型并在外层验证折评估。"
            f"不清洗基线 {base_ref2['accuracy']*100:.2f}% / {base_ref2['macro_f1']*100:.2f}%；"
            + "；".join(cl_items) + "。" + cl_concl
            + "；这与 SCE/GCE、Bootstrapping 与重复冲突清洗的结论一致：在领域预训练特征 + Mixup/EMA 下，训练折标签清洗收益不稳定。"
            "</p>"
        )
    # --- OOF re-check of label-noise handling and token pooling ---
    if exists("oof_opt_knn_raw_w04") and exists("oof_opt_sce"):
        base_ref3 = load("oof_opt_knn_raw_w04")
        bn, bb = base_ref3["overall_neural"], base_ref3["overall"]
        noise_keys = [("oof_opt_sce", "对称交叉熵 SCE"),
                      ("oof_opt_gce", "广义交叉熵 GCE"),
                      ("oof_opt_clean_drop", "重复冲突样本整组删除"),
                      ("oof_opt_clean_relabel", "重复冲突样本按多数重标"),
                      ("oof_opt_tokens_res", "token 注意力池化（含 mean 残差）"),
                      ("oof_opt_tokens_nomean", "token 注意力池化（纯学习池化）")]
        n_items = []
        for key, lbl in noise_keys:
            if not exists(key):
                continue
            d = load(key)
            n_items.append(
                f"{lbl}：神经 {d['overall_neural']['accuracy']*100:.2f}% / {d['overall_neural']['macro_f1']*100:.2f}%，"
                f"+kNN {d['overall']['accuracy']*100:.2f}% / {d['overall']['macro_f1']*100:.2f}%"
            )
        tok_note = ""
        if exists("oof_opt_tokens_nomean"):
            td = load("oof_opt_tokens_nomean")
            scr_base = scr.get("baseline", {}).get("acc_mean")
            scr_tok = scr.get("tokens_nomean", {}).get("acc_mean") or scr.get("tokens_res", {}).get("acc_mean")
            tok_note = (
                f"token 注意力池化的神经分支 OOF 略高于基线（{td['overall_neural']['accuracy']*100:.2f}% / "
                f"{td['overall_neural']['macro_f1']*100:.2f}% vs {bn['accuracy']*100:.2f}% / {bn['macro_f1']*100:.2f}%），"
                f"但与 kNN 混合后仅 {td['overall']['accuracy']*100:.2f}% / {td['overall']['macro_f1']*100:.2f}%"
                f"（基线 {bb['accuracy']*100:.2f}% / {bb['macro_f1']*100:.2f}%），Macro-F1 未提升"
            )
            if scr_base and scr_tok:
                tok_note += (
                    f"；且验证集筛选为 {scr_tok*100:.1f}%（低于基线 {scr_base*100:.1f}%），两个口径方向不一致，"
                    "属于不稳定收益，故仍保持向量输入（mean pooling）"
                )
            else:
                tok_note += "，收益不稳定，故仍保持向量输入（mean pooling）"
            tok_note += "。"
        opt_section += (
            "<p><b>标签噪声与 token 池化的 OOF 复核（固定 6 epoch、2 种子 5 折 OOF，不触碰验证折）：</b>"
            "此前验证集筛选发现 SCE/GCE 与重复冲突清洗未获益；按原分析要求，这里额外给出它们的严格 OOF 结果"
            "（清洗策略在 OOF 中同步作用于神经分支训练样本与 kNN 索引/标签）："
            + "；".join(n_items) + "。"
            f"基线为神经 {bn['accuracy']*100:.2f}% / {bn['macro_f1']*100:.2f}%、+kNN {bb['accuracy']*100:.2f}% / {bb['macro_f1']*100:.2f}%。"
            + tok_note +
            "SCE/GCE 与重复冲突清洗在 OOF 上同样未带来稳定收益，均不纳入最终模型。</p>"
        )
    # --- neutral / polarity specialised modelling (two-stage & aux polarity) ---
    polar_specs = [
        ("oof_opt_polar_two_stage", "两阶段分层分类（neutral vs 非 neutral → 正/负极性）"),
        ("oof_opt_polar_aux01", "多任务极性辅助头（λ=0.1）"),
        ("oof_opt_polar_aux03", "多任务极性辅助头（λ=0.3）"),
        ("oof_opt_polar_aux05", "多任务极性辅助头（λ=0.5）"),
    ]
    polar_present = [(k, lbl) for k, lbl in polar_specs if exists(k)]
    if exists("oof_opt_knn_raw_w04") and polar_present:
        base_d = load("oof_opt_knn_raw_w04")
        base_nn = base_d["overall_neural"]
        base_b = base_d["overall"]

        def _polar_cells(met, bmet=None):
            pc = met["per_class"]
            f1s = "/".join(f"{pc[c]['f1'] * 100:.1f}" for c in ["negative", "neutral", "positive"])
            neu_r = pc["neutral"]["recall"] * 100
            neu_f1 = pc["neutral"]["f1"] * 100
            if bmet is None:
                delta = "—"
            else:
                delta = (
                    f"Acc {(met['accuracy'] - bmet['accuracy']) * 100:+.2f} / "
                    f"Macro-F1 {(met['macro_f1'] - bmet['macro_f1']) * 100:+.2f}"
                )
            return f1s, neu_r, neu_f1, delta

        rows_a = ""
        for idx, (side_lbl, met) in enumerate([("神经", base_nn), ("+kNN", base_b)]):
            f1s, neu_r, neu_f1, _ = _polar_cells(met)
            if idx == 0:
                rows_a += f'<tr><td rowspan="2">基线：原始嵌入 kNN（w=0.40）</td><td>{side_lbl}</td>'
            else:
                rows_a += f'<tr><td>{side_lbl}</td>'
            rows_a += (
                f"<td>{met['accuracy'] * 100:.2f}</td><td>{met['macro_f1'] * 100:.2f}</td>"
                f"<td>{f1s}</td><td>{neu_r:.1f} / {neu_f1:.1f}</td><td>—</td></tr>"
            )

        rows_b_cmp = ""
        p_neural, p_blend = [], []
        for key, lbl in polar_present:
            d = load(key)
            for idx, (side_lbl, met) in enumerate([("神经", d["overall_neural"]), ("+kNN", d["overall"])]):
                f1s, neu_r, neu_f1, delta = _polar_cells(met, base_nn if idx == 0 else base_b)
                if idx == 0:
                    rows_a += f'<tr><td rowspan="2">{lbl}</td><td>{side_lbl}</td>'
                else:
                    rows_a += f'<tr><td>{side_lbl}</td>'
                rows_a += (
                    f"<td>{met['accuracy'] * 100:.2f}</td><td>{met['macro_f1'] * 100:.2f}</td>"
                    f"<td>{f1s}</td><td>{neu_r:.1f} / {neu_f1:.1f}</td><td>{delta}</td></tr>"
                )
            vb = d.get("vs_baseline", {})
            n = vb.get("neural", {})
            b = vb.get("blend", {})
            if n and b:
                dn, db = n["delta"], b["delta"]
                ci_a = b["bootstrap_candidate_accuracy"]
                ci_f = b["bootstrap_candidate_macro_f1"]
                mn = n["mcnemar_vs_baseline"]
                mb = b["mcnemar_vs_baseline"]
                p_neural.append(mn["pvalue"])
                p_blend.append(mb["pvalue"])
                rows_b_cmp += (
                    f"<tr><td>{lbl}</td>"
                    f"<td>{dn['accuracy'] * 100:+.2f} / {db['accuracy'] * 100:+.2f}</td>"
                    f"<td>{dn['macro_f1'] * 100:+.2f} / {db['macro_f1'] * 100:+.2f}</td>"
                    f"<td>{dn['neutral_recall'] * 100:+.2f} / {db['neutral_recall'] * 100:+.2f}</td>"
                    f"<td>[{ci_a['ci_low'] * 100:.1f}, {ci_a['ci_high'] * 100:.1f}] / "
                    f"[{ci_f['ci_low'] * 100:.1f}, {ci_f['ci_high'] * 100:.1f}]</td>"
                    f"<td>神经 {mn['b']}/{mn['c']}, p={mn['pvalue']:.3f}；"
                    f"+kNN {mb['b']}/{mb['c']}, p={mb['pvalue']:.3f}</td></tr>"
                )

        both_better = []
        best_cmp = None
        for key, lbl in polar_present:
            b = load(key).get("vs_baseline", {}).get("blend", {})
            if not b:
                continue
            da, df = b["delta"]["accuracy"], b["delta"]["macro_f1"]
            if best_cmp is None or da > best_cmp[0]:
                best_cmp = (da, df, lbl)
            if da > 0 and df > 0 and b["delta"]["neutral_recall"] > 0:
                both_better.append(lbl)
        all_p = p_neural + p_blend
        if both_better:
            concl_p = (
                f"其中 {'、'.join(both_better)} 在 +kNN 口径下 Acc、Macro-F1 与 neutral 召回均高于基线，"
                "仍需结合 McNemar 显著性进一步评估。"
            )
        elif best_cmp is not None:
            min_p = min(all_p) if all_p else 1.0
            sig_txt = (
                "神经与 +kNN 两口径的 McNemar 检验均不显著（p ≥ 0.05）"
                if min_p >= 0.05 else f"最小 McNemar p={min_p:.3f}"
            )
            concl_p = (
                f"所有候选在 +kNN 口径下均未同时超过基线的 Acc 与 Macro-F1（相对基线 Acc/Macro-F1 最佳变化为 "
                f"{best_cmp[0] * 100:+.2f} / {best_cmp[1] * 100:+.2f}pp，来自{best_cmp[2]}），且 neutral 召回未提升；"
                f"{sig_txt}，因此均未采用，部署配置保持不变。"
            )
        else:
            concl_p = "候选结果缺少与基线的配对对比字段，未采用。"

        scr_base_txt = ""
        if "baseline" in scr:
            scr_base_txt = (
                f"；同表基线为 {scr['baseline']['acc_mean'] * 100:.1f}% / "
                f"{scr['baseline']['f1_mean'] * 100:.1f}%"
            )
        scr_new = [
            (lbl, scr[k]) for k, lbl in [
                ("polar_two_stage", "两阶段分层分类"),
                ("polar_aux01", "极性辅助 λ=0.1"),
                ("polar_aux03", "极性辅助 λ=0.3"),
                ("polar_aux05", "极性辅助 λ=0.5"),
            ] if k in scr
        ]
        screen_sentence = ""
        if scr_new:
            accs = [r["acc_mean"] * 100 for _, r in scr_new]
            f1s_s = [r["f1_mean"] * 100 for _, r in scr_new]
            best_s = max(scr_new, key=lambda kv: (kv[1]["f1_mean"], kv[1]["acc_mean"]))
            screen_sentence = (
                f"验证集 2 种子筛选中，四种新候选的 Acc 为 {min(accs):.1f}%–{max(accs):.1f}%、"
                f"Macro-F1 为 {min(f1s_s):.1f}%–{max(f1s_s):.1f}%（Macro-F1 最高为 {best_s[0]} "
                f"{best_s[1]['f1_mean'] * 100:.1f}%）{scr_base_txt}。"
            )
        opt_section += (
            "<p><b>面向 neutral 与正负极性翻转的专门建模（验证集 2 种子筛选 + 固定 6 epoch、2 种子 5 折 OOF 复核）：</b>"
            "针对 neutral 低召回与正负极性翻转，我们在同一固定划分与不触碰验证折的 5 折 OOF 协议下实现并验证两类专门建模："
            "① <b>两阶段分层分类</b>：将分类头拆为 neutral vs 非 neutral 与 negative vs positive 两个二分类头，"
            "输出概率按 p(neg)=p(非neutral)·p(neg|非neutral)、p(neutral)、p(pos)=p(非neutral)·p(pos|非neutral) 组合，"
            "再与 kNN 后验按 w=0.40 混合；② <b>多任务极性辅助监督</b>：在 CMA-Fusion 主三分类头外增加指向共享主干的 "
            "positive vs negative 二分类辅助头（仅非 neutral 样本计算），总损失为 CE + λ·aux_CE，λ∈{0.1, 0.3, 0.5}。"
            "所有新开关默认关闭，原模型行为与历史检查点保持兼容。" + screen_sentence +
            "表 1 给出神经分支与 +kNN 混合的 OOF 整体指标、各类 F1 与 neutral 指标，表 2 给出相对固定基线的配对变化、"
            "bootstrap 95% 置信区间与 McNemar 检验（同一 5 折划分、固定 6 epoch、种子 42/43、kNN 索引仅用训练折）。"
            "<table><tr><th>候选</th><th>分支</th><th>OOF Acc (%)</th><th>OOF Macro-F1 (%)</th>"
            "<th>各类 F1 neg/neu/pos (%)</th><th>neutral Recall / F1 (%)</th>"
            "<th>相对基线 ΔAcc / ΔMacro-F1 (pp)</th></tr>" + rows_a + "</table>"
            "<table><tr><th>候选（相对基线）</th><th>ΔAcc 神经 / +kNN (pp)</th><th>ΔMacro-F1 神经 / +kNN (pp)</th>"
            "<th>Δneutral Recall 神经 / +kNN (pp)</th><th>候选 +kNN 95% CI Acc / Macro-F1 (%)</th>"
            "<th>McNemar vs 基线（b/c, p）</th></tr>" + rows_b_cmp + "</table>"
            "<p>" + concl_p + "</p>"
        )
    if opt_section:
        opt_section = opt_section.replace("<h3>4.6", "<h3>4.6", 1)
    # If screen table not present but later paragraphs are, add a basic section
    opt_section_block = opt_section if opt_section else ""
    if opt_section_block.startswith("<p>"):
        opt_section_block = "<h3>4.6 优化方向验证（5 折 OOF 复核）</h3>" + opt_section_block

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
<div class="sub">基于冻结预训练编码器、跨模态注意力门控融合网络（CMA-Fusion）与检索增强 kNN 后验混合</div>
<div class="meta">
  <span><b>课程：</b>人工智能</span>
  <span><b>{STUDENT}</b></span>
  <span><b>日期：</b>{DATE}</span>
</div>
<div class="meta" style="margin-top:1.2mm;">
  <span><b>GitHub 仓库地址：</b><a href="{GITHUB_URL}">{GITHUB_URL}</a></span>
</div>

<div class="cards">
  <div class="card acc"><div class="v">{final_val['accuracy']['mean']*100:.1f}%</div><div class="l">验证集 Accuracy（{n_ckpt} 模型集成 + kNN 混合）</div></div>
  <div class="card f1"><div class="v">{final_val['macro_f1']['mean']*100:.1f}%</div><div class="l">验证集 Macro-F1（同上；{n_oof_splits} 折 OOF：{oof['overall']['macro_f1']*100:.1f}%）</div></div>
  <div class="card gain"><div class="v">+{gain_vs_text_acc:.1f} / +{gain_vs_text_f1:.1f}</div><div class="l">相对仅文本的 Acc / Macro-F1 提升（百分点）</div></div>
  <div class="card oof"><div class="v">{final_val['weighted_f1']['mean']*100:.1f}%</div><div class="l">验证集 Weighted-F1（{n_oof_splits} 折 OOF Accuracy：{oof['overall']['accuracy']*100:.1f}%）</div></div>
</div>

<h2>1. 任务与数据</h2>
<p>给定配对的英文推文文本与配图，预测其情感标签为 <b>positive / neutral / negative</b> 三类。训练集 {n_train} 条（positive {train_label_counts['positive']}、negative {train_label_counts['negative']}、neutral {train_label_counts['neutral']}），测试集 {n_test_split} 条；<code>data/</code> 共 {n_data_pairs} 组图文，实际使用 {n_train + n_test_split} 组（其余 {n_unused} 组不在标签文件中，未使用）。数据挑战：(1) <b>类别不平衡</b>，neutral 仅约 {train_label_counts['neutral']/n_train*100:.1f}%；(2) 推文含 URL、@提及、RT、话题标签、颜文字、拉长词与编码噪声；(3) 配图常为表情包/信息图，图文可能互补也可能冲突。本文采用分层 8:2 划分（seed=42）：训练 {n_tr_split} 条、验证 {n_va_split} 条（negative {val_label_counts['negative']} / neutral {val_label_counts['neutral']} / positive {val_label_counts['positive']}），所有模型在同一划分上对比；最终模型在全部 {n_train} 条上训练 {n_ckpt} 个模型并集成，再与在全部训练集上构建的 kNN 检索后验按权重 {final['knn']['knn_weight']:.2f} 混合后预测测试集。为排除“只在单一验证划分上调参”的过拟合风险，额外报告分层 {n_oof_splits} 折交叉验证的 OOF（out-of-fold）结果。</p>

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

<h3>2.4 检索增强分支（加权 kNN 后验混合）</h3>
<p>冻结编码器的嵌入空间本身具有语义度量性质，且数据中存在转发、模板化推文与近似重复样本。为此，在不增加任何可训练参数的前提下，引入一个<b>非参数检索分支</b>：将文本、图像特征分别 L2 归一化后，以 <i>s(q,i) = α·cos(t<sub>q</sub>,t<sub>i</sub>) + (1−α)·cos(v<sub>q</sub>,v<sub>i</sub>)</i>（α={final['knn']['knn_text_weight']}）计算查询与全部训练样本的相似度，取最近邻 k={final['knn']['knn_k']} 个，按 <i>softmax(s/τ)</i>（τ={final['knn']['knn_temperature']}）加权投票得到 3 类后验 <i>p<sub>knn</sub></i>；最终概率为 <i>p = (1−w)·p<sub>CMA</sub> + w·p<sub>knn</sub></i>（w={final['knn']['knn_weight']}）。</p>
<p class="small"><b>为什么不容易过拟合：</b>kNN 没有可训练权重；在 {n_oof_splits} 折 OOF 敏感性网格中，{grid_txt}；我们取平台中部而非单点最优。每折的 kNN 索引只使用该折训练数据构建，验证样本从不进入索引；神经网络早停仅用该折验证集选择 epoch（两分支共享同一组概率，baseline 与混合模型受到同样的乐观偏差，因此对比公平）。最终预测时使用全部 {n_train} 条训练特征建索引。此外，单独使用 kNN 的 OOF Macro-F1 约 {np.mean([f['macro_f1_knn'] for f in oof['per_fold']])*100:.1f}%，必须与 CMA-Fusion 互补混合，因此该分支是正则化集成而非替代模型。</p>

<h2>3. 实验设置</h2>
<p><b>环境：</b>Windows，Python 3.13，PyTorch 2.15.0（CPU，16 核，约 16GB 内存），transformers 5.26.0，open_clip_torch 4.2.1，scikit-learn 1.7.2。特征一次性抽取并缓存：CLIP 图像特征 {n_train + n_test_split}×512（约 11 分钟），tweet-RoBERTa 文本特征 {n_train + n_test_split}×768（约 5 分钟/次，共三种文本配置）。<b>指标：</b>Accuracy、Macro-F1（主指标，关注少数类）、Weighted-F1 及各类 F1；主对比与基础消融为 {n_seeds_main} 个随机种子（42–{41+n_seeds_main}）均值±标准差，调参为 {n_seeds_tune} 个种子（42–{41+n_seeds_tune}）。</p>

<h2>4. 实验结果</h2>
<h3>4.1 验证集主对比（同一基础配置）</h3>
<table>
<tr><th>模型</th><th>Accuracy (%)</th><th>Macro-F1 (%)</th><th>Weighted-F1 (%)</th><th>各类 F1 (neg/neu/pos)</th><th>说明</th></tr>
{zs_row}
{main_rows}
</table>
<div class="fig"><img src="{fig_main}" style="width:88%;"></div>
<div class="caption">图 2　各模型在验证集上的 Accuracy 与 Macro-F1（{n_seeds_main} 种子均值±标准差）</div>
<p><b>结论：</b>融合模型相对仅文本提升约 {(base_s['accuracy']['mean']-text_s['accuracy']['mean'])*100:.1f}pp Accuracy、{(base_s['macro_f1']['mean']-text_s['macro_f1']['mean'])*100:.1f}pp Macro-F1，相对仅图像提升约 {(base_s['accuracy']['mean']-image_s['accuracy']['mean'])*100:.1f}pp Accuracy、{(base_s['macro_f1']['mean']-image_s['macro_f1']['mean'])*100:.1f}pp Macro-F1，多模态融合有效。各融合结构间差距多在标准差量级内，CMA-Fusion 的 Macro-F1 不弱于早期/晚期/GMU，且提供可解释的模态注意力。经调参（Mixup α=0.4 + EMA）后的 CMA-Fusion 单模型平均为 {final['summary_seed_neural']['accuracy']['mean']*100:.1f}% Accuracy / {final['summary_seed_neural']['macro_f1']['mean']*100:.1f}% Macro-F1，{n_final_models} 模型集成达到 <b>{final_neural['accuracy']['mean']*100:.1f}% / {final_neural['macro_f1']['mean']*100:.1f}%</b>；进一步加入 kNN 检索后验混合（w={final['knn']['knn_weight']:.2f}）后达到 <b>{final_val['accuracy']['mean']*100:.1f}% Accuracy、{final_val['macro_f1']['mean']*100:.1f}% Macro-F1、{final_val['weighted_f1']['mean']*100:.1f}% Weighted-F1</b>（验证集；± 为各单模型的标准差）。{n_oof_splits} 折 OOF（固定轮次、不触碰验证折）独立验证中，kNN 混合使 Accuracy 从 {oof['overall_neural']['accuracy']*100:.1f}% 提升到 <b>{oof['overall']['accuracy']*100:.1f}%</b>（{n_oof_splits} 折中 {oof_stable_cnt} 折 Accuracy 不降），Macro-F1 从 {oof['overall_neural']['macro_f1']*100:.1f}% 变化到 {oof['overall']['macro_f1']*100:.1f}%（基本持平，因 EMA 与集成已提升神经分支 F1）。{nested_oof_txt}</p>

<h3>4.2 超参数搜索（验证集，{n_seeds_tune} 种子均值±标准差）</h3>
<table>
<tr><th>配置（相对基础配置的单因素改动）</th><th>Accuracy (%)</th><th>Macro-F1 (%)</th><th>Weighted-F1 (%)</th></tr>
{tune_rows}
</table>
<p>最终选择综合 Acc 与 Macro-F1 最优的神经网络配置：<b>h=128, dropout=0.3, lr=1e-3, wd=1e-4, 模态Dropout=0.1, Q=4, CE + Mixup α=0.4</b>（写入 <code>outputs/best_config.json</code>）；并在其上固定附加经 OOF 验证的 kNN 检索分支（k={final['knn']['knn_k']}, τ={final['knn']['knn_temperature']}, α={final['knn']['knn_text_weight']}, w={final['knn']['knn_weight']}）。Mixup 提升明显且稳定；{q8_note}其余尝试（更强/更弱正则化、特征标准化、CLS/末四层池化、token 注意力池化、标签噪声清洗与鲁棒损失等，详见 4.6 节）均未在验证集/OOF 上稳定超过现有配置，因此未采用，避免为追逐验证集噪声而过拟合。</p>

<h3>4.3 消融实验：单模态 / 多模态与各改进项</h3>
<table>
<tr><th>设置</th><th>Accuracy (%)</th><th>Macro-F1 (%)</th><th>备注</th></tr>
{abl_rows}
</table>
<div class="note"><b>消融结论：</b>
① <b>模态贡献（必需消融）</b>：仅文本 {text_s['accuracy']['mean']*100:.1f}% / {text_s['macro_f1']['mean']*100:.1f}%，仅图像 {image_s['accuracy']['mean']*100:.1f}% / {image_s['macro_f1']['mean']*100:.1f}%，多模态基础 {base_s['accuracy']['mean']*100:.1f}% / {base_s['macro_f1']['mean']*100:.1f}%，最终 {final_val['accuracy']['mean']*100:.1f}% / {final_val['macro_f1']['mean']*100:.1f}%——<b>多模态始终显著优于任一单模态</b>；图像单模态已具较强判别力（{image_s['accuracy']['mean']:.3f}），CLIP 特征捕获了表情/场景信息，与文本互补。<br>
② <b>文本清洗</b>：{raw_txt}。原始文本在基础配置下反而略高（但 Mixup α=0.4 下两者接近：原始文本 {load('refine_raw_mx04')['summary']['accuracy']['mean']*100:.1f}% / {load('refine_raw_mx04')['summary']['macro_f1']['mean']*100:.1f}%，清洗文本（仅神经网络，{n_seeds_tune} 种子）{load('tune_mixup0.4')['summary']['accuracy']['mean']*100:.1f}% / {load('tune_mixup0.4')['summary']['macro_f1']['mean']*100:.1f}%，详见 refine_raw_mx04），说明领域预训练 tweet-RoBERTa 本身对推文噪声鲁棒，清洗（拆分话题标签/压缩拉长词）可能同时删去了少量情感线索，清洗并非性能关键因素。<br>
③ <b>编码器领域</b>：{rb_txt}；领域继续预训练的文本编码器是文本分支主要收益来源。<br>
④ <b>类别不平衡损失</b>：{wce_txt}；{focal_txt}（均未超过普通 CE），说明 neutral 低召回并非单纯样本少（其边界本身模糊），强行重加权反而损失 positive 精度。<br>
⑤ <b>模态 Dropout</b>：{md_txt}<br>
⑥ <b>Mixup</b>：α=0.4 在基础配置上稳定提升约 {d_mx[0]:+.1f}pp Acc 与 {d_mx[1]:+.1f}pp Macro-F1，是性价比最高的单模型改进。<br>
⑦ <b>kNN 检索后验混合（本文新增）</b>：在 {n_oof_splits} 折 OOF 上，最终等权集成（clean/raw/early CMA + EMA，每成员 {err_seed_txt}）{oof['overall_neural']['accuracy']*100:.1f}% / {oof['overall_neural']['macro_f1']*100:.1f}% → 与 kNN 混合后 <b>{oof['overall']['accuracy']*100:.1f}% / {oof['overall']['macro_f1']*100:.1f}%</b>（{(oof['overall']['accuracy']-oof['overall_neural']['accuracy'])*100:+.1f}pp Acc / {(oof['overall']['macro_f1']-oof['overall_neural']['macro_f1'])*100:+.1f}pp F1），逐折 Accuracy 变化为 {", ".join(f"{(f['accuracy_blend']-f['accuracy_neural'])*100:+.1f}" for f in oof['per_fold'])}pp；在验证集 {n_final_models} 模型集成上 {final_neural['accuracy']['mean']*100:.1f}% → {final_val['accuracy']['mean']*100:.1f}%（{(final_val['accuracy']['mean']-final_neural['accuracy']['mean'])*100:+.1f}pp）。kNN 单分支仅 {np.mean([f['accuracy_knn'] for f in oof['per_fold']])*100:.1f}% Acc，其价值来自与参数化模型的误差互补，且无额外训练参数，过拟合风险低。</div>

<h3>4.4 最终模型、验证集误差与测试集预测</h3>
<div class="two">
<div style="flex:1.0;">
<table>
<tr><th>验证集（最终配置，{n_final_models} 模型集成 + kNN 混合）</th><th>数值 (%)</th></tr>
<tr><td>Accuracy</td><td>{valm['accuracy']*100:.1f}</td></tr>
<tr><td>Macro-F1</td><td>{valm['macro_f1']*100:.1f}</td></tr>
<tr><td>Weighted-F1</td><td>{valm['weighted_f1']*100:.1f}</td></tr>
<tr><td>各类 F1（neg / neu / pos）</td><td>{val_pc}</td></tr>
</table>
<p class="small">最终模型：在全部 {n_train} 条训练数据上训练 {n_final_models} 个模型（{member_txt}），每个模型固定 {final_epochs} epoch（余弦退火，Mixup α=0.4），推理时对各模型 softmax 概率按权重平均，再与基于全部 {n_train} 条训练特征构建的 kNN 后验按 w={final['knn']['knn_weight']} 混合。上表与图 3、坏例分析均由同一最终验证集产物（{n_final_models} 模型集成 + kNN）生成，与 4.1 节验证集指标一致（{final_val['accuracy']['mean']*100:.1f}% Acc / {final_val['macro_f1']['mean']*100:.1f}% Macro-F1）。</p>
</div>
<div style="flex:1.05;">
<div class="fig"><img src="{fig_conf}" style="width:100%;"></div>
<div class="caption">图 3　验证集混淆矩阵（左：计数；右：行归一化召回率）</div>
</div>
</div>
<p><b>测试集预测分布：</b>{dist_txt}（共 {n_test} 条，见 <code>outputs/test_with_label.txt</code>），与训练集类别比例接近，说明模型未出现明显的类别坍缩。kNN 分支使部分边界样本的预测发生改变，但整体类别比例保持稳定。</p>

<h3>4.5 跨模态注意力分析与坏例分析</h3>
<div class="two">
<div style="flex:1.0;">
<div class="fig"><img src="{fig_attn}" style="width:100%;"></div>
<div class="caption">图 4　各查询对文本 / 图像的平均注意力权重</div>
</div>
<div style="flex:1.35;">
<p>{n_queries_att} 个可学习查询对文本的平均注意力分别为 {attn_per_q}，整体文本注意力 {att_overall*100:.1f}%、图像 {(1-att_overall)*100:.1f}%。注意力分支{att_bias}，而文本语义主要通过强编码器特征与门控 summary 进入分类头；{att_pattern}。这与数据特性一致：仅文本（{text_s['accuracy']['mean']*100:.1f}%）已提供主要判别信号，仅图像（{image_s['accuracy']['mean']*100:.1f}%）可补充表情/场景/meme 线索，CMA-Fusion 通过“注意力 + 门控”自适应整合两者。</p>
<p><b>坏例分析：</b>验证集共 {an['n_errors']} 条错误（错误率 {an['error_rate']*100:.1f}%），错误对分布：{", ".join(f"{k}: {v}" for k, v in an['errors_by_pair'].items())}。典型错误：</p>
</div>
</div>
<table>
<tr><th>guid</th><th>推文文本（截断）</th><th>真实</th><th>预测</th><th>P(真实)</th><th>可能原因</th></tr>
{bad_rows}
</table>
<p class="small">坏例集中在 neutral 与正/负边界（弱情感/混合情绪、标注主观）、反讽/否定、以及图文冲突（meme/表情包需视觉文字推理）。改进方向：端到端微调编码器或 LoRA、引入 OCR 与 patch-token 级跨模态交互、少数类回译/图文重配对增广、标签平滑与双标注一致性建模、多模型集成与置信度校准。</p>

{opt_section_block}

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
<tr><td>验证集指标随种子波动；个别模型差异小于方差</td><td>验证集 {n_va_split} 条，neutral 仅 {val_label_counts['neutral']} 条；单次划分上调参容易过拟合</td><td>主结论以多随机种子均值±标准差报告；最终模型 {n_ckpt} 个模型集成；kNN 混合增益用 {n_oof_splits} 折 OOF 与逐折方向一致性验证，并保留宽平台中部超参数</td></tr>
<tr><td>kNN 检索分支评估时的信息泄漏风险</td><td>若用验证集自身或已见样本构建近邻索引，会高估效果</td><td>严格用训练折特征/标签建索引、验证折做查询；最终预测才用全部 {n_train} 条训练样本；测试脚本断言 guid 顺序与提交文件一致</td></tr>
<tr><td>训练轮数与早停评估的乐观偏差</td><td>固定 8 epoch 未在 OOF 复核；用验证折选 epoch 会轻微高估性能</td><td>新增固定轮数 OOF 扫描（4/5/6/8/10/12）与嵌套早停评估，最终模型固定为 OOF 平台中部的 6 epoch；报告同时给出 bootstrap 置信区间与 McNemar 检验</td></tr>
<tr><td>报告数字与实验结果脱节</td><td>早期报告中存在硬编码的种子数、区间数字与单模型坏例分析</td><td><code>generate_report.py</code> 所有数字均从结果 JSON 读取；<code>analyze.py</code> 直接复用最终集成验证产物，不再重新训练模型</td></tr>
</table>

<h2>6. 复现说明</h2>
<p><b>代码结构：</b><code>src/</code> 按 preprocess / data / extract_features / models / retrieval / train / run_experiments / train_final / predict / analyze / make_figures 拆分，实验统一入口 <code>run_experiments.py</code>；<code>requirements.txt</code> 固定环境版本；git 分阶段提交（工程框架 → 特征抽取 → 模型与训练 → 实验流程 → 最终结果与报告）。<b>完整流程：</b></p>
<div class="note small">
① <code>pip install -r requirements.txt</code>；将 <code>data/ train.txt test_without_label.txt</code> 置于项目根目录<br>
② 抽取特征：<code>python -m src.extract_features image --offline</code>；<code>python -m src.extract_features image --augment flip --seed 0 --offline</code>（TTA/翻转增广）；<code>python -m src.extract_features text --clean --keep_logits --save_tokens --offline</code>（含 token 序列缓存）；<code>python -m src.extract_features text --tag tweet_roberta_raw --offline</code>；<code>python -m src.extract_features text --text_model roberta-base --tag roberta_base --clean --offline</code><br>
③ 实验：<code>python -m src.run_experiments --suite main</code>（默认种子 42–46）；<code>--suite tuning --seeds 42,43,44</code>；<code>--suite ablation --seeds 42,43,44</code>；<code>--suite final</code>（最终集成验证产物）；<code>--suite oof --seeds 42,43</code>（{n_oof_splits} 折 OOF）<br>
④ 优化验证：<code>python -m src.run_optimizations epochs --epochs 6,8,10,12 --seeds 42,43</code>；<code>python -m src.run_optimizations nested --seeds 42,43</code>；<code>python -m src.knn_grid</code>（kNN 超参 OOF 网格与 LOFO 估计）；<code>python -m src.ensemble_oof --members ...</code>（集成成员权重）<br>
⑤ 最终训练与预测：<code>python -m src.train_final --config outputs/best_config.json</code>（按配置中的成员与固定轮数训练集成）；<code>python -m src.predict --out outputs/test_with_label.txt</code><br>
⑥ 分析与报告：<code>python -m src.analyze</code>；<code>python -m src.make_figures</code>；<code>python report/generate_report.py</code>；测试：<code>python -m pytest tests -q</code>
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
