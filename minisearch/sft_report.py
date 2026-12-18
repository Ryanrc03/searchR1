"""Render the SFT learning curves and the interim or final validation report."""

from matplotlib.figure import Figure


def report(out, meta, rows, best_epoch, stopped):
    best, last = rows[best_epoch - 1], rows[-1]
    xs = [r["epoch"] for r in rows]
    panels = [
        ("Masked loss", ["train_loss", "val_loss"]),
        ("Updates", ["grad_norm"]),
        ("Adapter L2 change", ["delta"]),
        ("Greedy H1", ["em", "f1", "valid_rate", "coverage"]),
        ("Per question", ["searches", "distinct_answers"]),
        ("Four samples", ["sample_em", "nonzero_rate"]),
    ]
    fig = Figure(figsize=(12, 7), constrained_layout=True)
    for ax, (title, keys) in zip(fig.subplots(2, 3).flat, panels):
        ax.axvline(best_epoch, color="0.6", ls="--", lw=1)
        for key in keys:
            ax.plot(xs, [r[key] for r in rows], marker="o", label=key)
        ax.set(title=title, xlabel="Epoch", xticks=xs)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(f"SFT validation | selected epoch {best_epoch} (dashed)")
    fig.savefig(out / "curves.png", dpi=130)

    status = (
        "触发早停"
        if stopped
        else ("达到轮数上限" if len(rows) == meta["epochs"] else "训练中")
    )
    lines = [
        "# MiniSearch SFT Warm Start",
        "",
        f"{status}，已完成 {len(rows)}/{meta['epochs']} 轮，耗时 {sum(r['seconds'] for r in rows) / 60:.1f} 分钟。"
        f"种子 {meta['seed']}，耐心值 {meta['patience']}。仅使用 HotpotQA train。",
        f"训练 {len(meta['train_ids'])} 题，保留 {meta['train_demos']} 条示范。验证 {len(meta['validation_ids'])} 题，"
        f"其中 {meta['validation_demos']} 条示范用于验证损失。生成评估覆盖全部验证题。",
        "",
        "![训练与验证曲线](curves.png)",
        "",
        "|轮次|步数|训练损失|验证损失|梯度范数|参数变化 L2|EM|F1|合法终答|平均搜索|证据覆盖|采样 EM|不同答案数|非零方差组|",
        "|" + "---:|" * 14,
    ]
    for r in rows:
        lines.append(
            f"|{r['epoch']}|{r['steps']}|{r['train_loss']:.5f}|{r['val_loss']:.5f}|"
            f"{r['grad_norm']:.4f}|{r['delta']:.4f}|{r['em']:.1%}|{r['f1']:.1%}|"
            f"{r['valid_rate']:.1%}|{r['searches']:.2f}|{r['coverage']:.1%}|"
            f"{r['sample_em']:.1%}|{r['distinct_answers']:.2f}|{r['nonzero_rate']:.1%}|"
        )
    if len(rows) == 1:
        trend = "只有一轮数据，暂时无法判断收敛和过拟合。"
    elif (
        last["train_loss"] < best["train_loss"] and last["val_loss"] > best["val_loss"]
    ):
        trend = "最低验证损失之后，训练损失继续下降而验证损失回升，有过拟合迹象。"
    elif last == best:
        trend = "本轮验证损失创下新低，尚不能确认已经收敛。"
    else:
        trend = f"验证损失已连续 {len(rows) - best_epoch} 轮没有改善，未见明确的过拟合趋势。"
    peak = max(rows, key=lambda r: r["nonzero_rate"])
    lines.extend(
        [
            "",
            "训练损失按示范数加权，梯度范数取各步裁剪前均值，参数变化取轮末与轮初之差。证据覆盖要求所有支持段落可见。",
            "",
            "## 收敛与过拟合",
            "",
            f"验证损失从首轮 {rows[0]['val_loss']:.5f} 到本轮 {last['val_loss']:.5f}。{trend}",
            "",
            "## GRPO 冷启动",
            "",
            f"按最低验证损失 {best['val_loss']:.5f} 选中 [epoch-{best_epoch:02d}](epoch-{best_epoch:02d}/)，"
            f"对应 [best](best/)。贪心 EM {best['em']:.1%}，每题四次采样平均得到 "
            f"{best['distinct_answers']:.2f} 个不同的规范化合法答案，EM 奖励非零方差组占 {best['nonzero_rate']:.1%}。",
            f"第 {peak['epoch']} 轮的非零方差组占比最高，达到 {peak['nonzero_rate']:.1%}。"
            "只有同组有对有错，严格 EM 才提供组内差异。全对和全错都会使该比例下降。",
            "采样指标仅用于诊断，不参与选择。单种子验证无法证明哪个起点在后续 GRPO 中表现最好。",
        ]
    )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
