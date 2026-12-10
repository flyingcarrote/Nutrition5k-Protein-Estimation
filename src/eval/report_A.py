"""Create the four P2 slides and detailed classification figures from saved predictions."""
import argparse
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_curve

from src.data.problem_a import OUT, FIG, data, labels
from src.eval.metrics import metrics

INK = "#172e35"
TEAL = "#16756a"
RED = "#a44835"
MUTED = "#50676b"
PAPER = "#fafaf6"
NAMES = {"A1": "ResNet-50", "A2": "DINOv2 probe", "A3": "CLIP zero-shot"}


def slide(page, title, sub, stage):
    f = plt.figure(figsize=(13.33, 7.5), facecolor=PAPER)
    f.text(.05, .93, title, fontsize=25, weight="bold", color=INK, va="top")
    f.text(.05, .845, sub, fontsize=13, color=MUTED, va="top")
    f.text(.05, .035, "Nutrition5k  /  Ingredient recognition", fontsize=10, color=MUTED)
    f.text(.95, .035, f"{stage}   ·   {page:02d}", ha="right", fontsize=10, color=MUTED)
    return f


def image_at(f, rect, ds, i):
    ax = f.add_axes(rect)
    with Image.open(ds.root / ds.df.iloc[i].rgb_path) as img:
        ax.imshow(img.convert("RGB"))
    ax.axis("off")


def words(names, mask):
    return ", ".join(np.asarray(names)[mask]) or "none"


def save_fig(f, path):
    f.savefig(path, dpi=150, bbox_inches="tight", facecolor=f.get_facecolor())
    plt.close(f)


def example_ids(ds, y, pred):
    equal = (pred == y).all(axis=1)
    errors = ((pred == 0) & (y == 1)).sum(axis=1) + ((pred == 1) & (y == 0)).sum(axis=1)
    exact = np.flatnonzero(equal & (y.sum(axis=1) > 0))
    bad = np.flatnonzero(~equal & (y.sum(axis=1) > 0))
    def distinct(order):
        seen, selected = set(), []
        for idx in order:
            key = ds.df.iloc[idx].plate_group
            if key not in seen:
                selected.append(idx)
                seen.add(key)
                if len(selected) == 4:
                    break
        return selected
    return distinct(exact[np.argsort(-y[exact].sum(axis=1), kind="stable")]), distinct(
        bad[np.argsort(-errors[bad], kind="stable")])


def draw_scatter(ax, counts, ap, names, hp):
    ax.scatter(counts[~hp], ap[~hp], color="#7f9999", s=28, label="Other labels")
    ax.scatter(counts[hp], ap[hp], color=TEAL, s=36, label="High-protein labels")
    for i in set([int(np.nanargmin(ap)), int(np.nanargmax(ap)), int(np.argmax(counts))]):
        ax.annotate(names[i], (counts[i], ap[i]), xytext=(3, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Positive dishes in training", ylabel="Average precision", ylim=(-.02, 1.08))
    ax.margins(x=.14)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.14)


def render(run, split):
    train, ds = data("train"), data(split)
    record = json.loads((OUT / f"{run}.json").read_text())
    frame = pd.read_csv(OUT / f"{run}_{split}_probs.csv", float_precision="round_trip").set_index("dish_id")
    p = frame.loc[ds.ids, ds.ingr_columns].to_numpy()
    y = labels(ds).astype(bool)
    cut = np.asarray(record["thresholds"])
    pred = p >= cut
    names = ds.meta["ingr_names"]
    counts = labels(train).sum(axis=0)
    hp = np.isin(ds.ingr_columns, ds.meta["high_protein_columns"])
    summary, by_label = metrics(ds, p, cut.tolist())
    by_label = pd.DataFrame(by_label)
    dest = FIG / (split + "_" + run)
    dest.mkdir(parents=True, exist_ok=True)
    by_label.insert(1, "train_count", counts.astype(int))
    by_label.to_csv(dest / "per_label.csv", index=False)
    ap = by_label.AP.to_numpy()
    good, bad = example_ids(ds, y, pred)
    if not good or not bad:
        raise ValueError("Need both exact-match and error examples")
    examples = []
    for category, items in [("exact match", good), ("error", bad)]:
        for i in items:
            examples.append(dict(category=category, dish_id=ds.ids[i], true=words(names, y[i]),
                         predicted=words(names, pred[i]), missed=words(names, y[i] & ~pred[i]),
                         extra=words(names, ~y[i] & pred[i])))
    pd.DataFrame(examples).to_csv(dest / "examples.csv", index=False)
    f, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    draw_scatter(ax, counts, ap, names, hp)
    save_fig(f, dest / "ap_vs_frequency.png")
    f, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    for j in np.argsort(-counts, kind="stable")[:10]:
        if len(np.unique(y[:, j])) == 2:
            fpr, tpr, _ = roc_curve(y[:, j], p[:, j])
            ax.plot(fpr, tpr, label=names[j])
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Ten most frequent training ingredients")
    ax.legend(fontsize=8, loc="lower right")
    save_fig(f, dest / "roc_top10.png")
    missed = (y & ~pred).astype(int)
    extra = (pred & ~y).astype(int)
    co = missed.T @ extra
    pd.DataFrame(co, index=names, columns=names).to_csv(dest / "paired_errors.csv", index_label="missed / extra")
    f, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    im = ax.imshow(co, cmap="YlGnBu", interpolation="nearest")
    ax.set_xticks(range(30), names, fontsize=7, rotation=90)
    ax.set_yticks(range(30), names, fontsize=7)
    ax.set(xlabel="Extra prediction", ylabel="Missed ingredient", title="Errors on the same dish")
    f.colorbar(im, ax=ax, label="Number of dishes")
    save_fig(f, dest / "paired_errors.png")
    f = plt.figure(figsize=(14, 8))
    for pos, i in enumerate(good + bad):
        ax = f.add_subplot(2, 4, pos + 1)
        with Image.open(ds.root / ds.df.iloc[i].rgb_path) as img:
            ax.imshow(img.convert("RGB"))
        caption = ("GT = predicted: " + words(names, y[i])) if pos < len(good) else (
            "Missed: " + words(names, y[i] & ~pred[i]) + "\nExtra: " + words(names, ~y[i] & pred[i]))
        ax.set_xlabel("\n".join(textwrap.fill(line, 36) for line in caption.splitlines()), fontsize=8)
        ax.set_title(ds.ids[i], fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    f.tight_layout()
    save_fig(f, dest / "examples.png")

    stage = "Held-out test" if split == "test" else "Validation"
    with PdfPages(dest / "P2_slides.pdf") as pdf:
        f = slide(7, "Which ingredients are on this plate?", "One overhead RGB image yields 30 independent ingredient scores.", stage)
        ix = good[0]
        image_at(f, [.05, .23, .48, .53], ds, ix)
        f.text(.06, .18, ds.ids[ix] + "   ·   " + split, color=MUTED, fontsize=11)
        for y_pos, heading, body in [
                (.71, "One dish can have several labels", "The recorded ingredients on this plate include " +
                 words(names, y[ix]) + " within our vocabulary."),
                (.49, "A 5 g presence threshold", "After merging synonyms, the 30 most frequent ingredients in training define the vocabulary."),
                (.27, "A fixed, plate-aware split", "2,355 training dishes, 277 validation dishes and 499 held-out test dishes.")]:
            f.text(.55, y_pos, heading, weight="bold", color=INK, fontsize=16)
            f.text(.55, y_pos-.045, textwrap.fill(body, 54), color=MUTED, fontsize=12, va="top")
        pdf.savefig(f); plt.close(f)
        f = slide(8, "Three ways to recognize ingredients", "All three models use the same whole-plate view at 224 × 224 pixels.", stage)
        for y_pos, tag, title, line1, line2 in [
                (.66, "A1", "Fine-tune ResNet-50", "Fine-tune the ImageNet backbone and a 30-output head for up to eight epochs per seed.",
                 "Learns food-specific cues. Small training sets can lead to overfitting."),
                (.46, "A2", "Train a DINOv2 linear probe", "Fit 30 logistic outputs on a frozen 768-dimensional CLS embedding.",
                 "Fast to fit. The linear head can miss small ingredients in a whole-plate embedding."),
                (.26, "A3", "Match CLIP images and text", "Score each food prompt against a generic dish prompt.",
                 "Requires no labeled training images. Scores depend on how the food is described.")]:
            f.text(.06, y_pos, tag, size=24, weight="bold", color=TEAL)
            f.text(.14, y_pos+.012, title, size=17, weight="bold", color=INK)
            f.text(.14, y_pos-.045, line1, size=12, color=INK)
            f.text(.14, y_pos-.092, line2, size=11, color=MUTED)
        pdf.savefig(f); plt.close(f)
        if split == "test":
            comp = pd.read_csv(OUT / "model_comparison.csv")
            table = [[NAMES[r.model], (f"{r.mAP_mean:.3f} ± {r.mAP_sd:.3f}" if r.seeds > 1 else f"{r.mAP_mean:.3f}"),
                      f"{r.micro_F1_mean:.3f}", f"{r.macro_F1_mean:.3f}"] for r in comp.itertuples()]
            paired = json.loads((OUT / "paired_bootstrap.json").read_text())
            lo, hi = paired["percentile_CI95"]
            note = f"Test mAP difference, A2 − A1: {paired['point']:+.3f} (paired 95% CI {lo:+.3f} to {hi:+.3f})."
        else:
            runs = [json.loads(path.read_text()) for path in OUT.glob("A_*.json")]
            rows = []
            for model in NAMES:
                block = [r["val"] for r in runs if r["model"] == model]
                if block:
                    av = pd.DataFrame(block).mean()
                    rows.append([NAMES[model], f"{av.mAP:.3f}", f"{av.micro_F1:.3f}", f"{av.macro_F1:.3f}"])
            table = rows
            note = "Includes completed validation runs only."
        title = "ResNet-50 leads on test mAP" if split == "test" and comp.loc[comp.mAP_mean.idxmax(), "model"] == "A1" else "Ingredient recognition by model and label"
        f = slide(9, title, "mAP measures ranking across 30 ingredients. The F1 scores use thresholds selected on validation.", stage)
        ax = f.add_axes([.05, .43, .46, .25]); ax.axis("off")
        tab = ax.table(cellText=table, colLabels=["Model", "mAP", "Micro F1", "Macro F1"], cellLoc="center",
                       colWidths=[.33,.29,.19,.19], loc="upper left", bbox=[0,0,1,1])
        tab.auto_set_font_size(False); tab.set_fontsize(11)
        for (row, col), cell in tab.get_celld().items():
            cell.set_edgecolor(PAPER); cell.set_facecolor(TEAL if row==0 else "#e3ece9")
            if row==0: cell.get_text().set_color("white")
        f.text(.055, .36, textwrap.fill(note, 52), color=MUTED, size=11, va="top")
        if split == "test":
            hp_mean = comp.set_index("model").high_protein_micro_recall_mean
            f.text(.055, .23, "Recall across eight high-protein foods", size=14, color=INK, weight="bold")
            f.text(.055, .17, f"DINOv2 {hp_mean['A2']:.1%}    ResNet-50 {hp_mean['A1']:.1%}    CLIP {hp_mean['A3']:.1%}", size=11, color=MUTED)
        else:
            f.text(.055, .23, f"High-protein recall: {summary['high_protein_micro_recall']:.1%}", size=16, color=INK, weight="bold")
            f.text(.055, .17, f"Eight labels pooled  ·  {NAMES[record['model']]}, seed {record['seed']}", size=10, color=MUTED)
        ax = f.add_axes([.6,.23,.34,.48]); draw_scatter(ax, counts, ap, names, hp)
        ax.set_title(f"{NAMES[record['model']]} · seed {record['seed']}", size=11)
        pdf.savefig(f); plt.close(f)
        f = slide(10, "What the classifier missed", f"Two {split} dishes from the {NAMES[record['model']]} run, seed {record['seed']}.", stage)
        for x, i, heading in [(.05, good[0], "All Top-30 labels recovered"), (.54, bad[0], "A plate with multiple errors")]:
            f.text(x, .74, heading, fontsize=15, color=TEAL if i == good[0] else RED, weight="bold")
            image_at(f,[x,.39,.40,.32],ds,i)
            cap = "Correct: "+words(names,y[i]) if i == good[0] else ("Missed: "+words(names,y[i]&~pred[i])+
                                                                     "\nExtra: "+words(names,~y[i]&pred[i]))
            f.text(x,.35,"\n".join(textwrap.fill(z, 60) for z in cap.splitlines()), size=11, color=INK, va="top")
        f.text(.05,.12,"The protein regressor receives all 30 scores, including uncertainty about missed foods.", color=INK, fontsize=14)
        pdf.savefig(f); plt.close(f)
    if split == "test":
        hpf = int((y[:, hp] & ~pred[:, hp]).sum())
        npos = int(y[:, hp].sum())
        hardest = int(np.nanargmin(ap))
        easiest = int(np.nanargmax(ap))
        speaker = [
            ("7 · Task and labels · 40 seconds",
             f"Given a single overhead image, we predict which ingredients a dish contains. "
             f"For example, our labels for the pictured plate are {words(names, y[good[0]])}. "
             "A label counts when the ingredient reaches five grams. We merged synonyms and ranked ingredient "
             "frequency using only training dishes. This gives us 30 independent decisions per image. "
             "The supervised models learn from the same 2,355 training dishes. We use 277 validation dishes for selection."),
            ("8 · Three competing models · 40 seconds",
             "We used an eight-epoch budget per seed for ResNet-50. It updates the entire "
             "network and gives greater loss weight to rare positive examples. DINOv2 holds its visual encoder "
             "fixed and learns a linear layer on the plate embedding. CLIP learns no weights on these dishes. "
             "It compares each ingredient prompt with a generic dish prompt. Each approach can predict several "
             "foods or none of the 30."),
            ("9 · Results · 55 seconds",
             f"We selected {NAMES[record['model']]} using average validation mAP. On the 499 held-out dishes, "
             f"the difference in macro average precision between the DINOv2 probe and fine-tuned ResNet was "
             f"{paired['point']:+.3f}, with a paired plate-bootstrap interval of {lo:+.3f} to {hi:+.3f}. "
             f"In the selected seed-zero model, {names[easiest]} had the highest AP at {ap[easiest]:.2f}, "
             f"and {names[hardest]} had the lowest at {ap[hardest]:.2f}. F1 uses thresholds frozen on validation. "
             f"Across seeds, DINOv2 recovered {hp_mean['A2']:.1%} of high-protein occurrences and ResNet recovered {hp_mean['A1']:.1%}."),
            ("10 · Errors and handoff · 40 seconds",
             f"The left dish shows an exact match within the 30-label vocabulary. On the right dish, "
             f"the missed ingredients were {words(names, y[bad[0]] & ~pred[bad[0]])}. Across the eight "
             f"high-protein labels, this model missed {hpf} of {npos} labeled occurrences. For the next "
             "stage we pass every ingredient score to the protein regressor. The regression experiments "
             "will measure whether those scores improve protein estimation.")
        ]
        (dest / "speaker_notes.txt").write_text("\n\n".join(h + "\n" + t for h, t in speaker) + "\n")
    print(dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    run = args.run or json.loads((OUT / "selection.json").read_text())["deployment_run"]
    render(run, args.split)
