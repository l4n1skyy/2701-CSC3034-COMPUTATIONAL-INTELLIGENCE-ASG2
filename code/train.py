"""Explore the dataset, then train, test and compare the neural networks.

Writes figures, trained models and results.md into ../outputs.
"""
import copy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from common import CLASSES, OUT, SENSOR_SETS, load, make_net, predict, save_model
from style import COLOURS, INK, SHADES

SEEDS = range(5)
CANDIDATES = [(8,), (16,), (32,), (32, 16), (64, 32)]
LR, BATCH, MAX_EPOCHS, PATIENCE = 0.01, 64, 300, 30
FIG = OUT / "figures"
report = []


def say(text=""):
    print(text, flush=True)
    report.append(text)


def table(header, rows):
    say("| " + " | ".join(header) + " |")
    say("|" + "---|" * len(header))
    for row in rows:
        say("| " + " | ".join(str(c) for c in row) + " |")
    say()


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


# ---------------------------------------------------------------- splitting
def random_split(y, seed):
    """70/15/15 train/validation/test, keeping the class proportions in each part."""
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for c in range(len(CLASSES)):
        idx = rng.permutation(np.flatnonzero(y == c))
        a, b = int(0.70 * len(idx)), int(0.85 * len(idx))
        for part, chunk in zip(parts, (idx[:a], idx[a:b], idx[b:])):
            part.extend(chunk)
    return [np.array(p) for p in parts]


def time_split(y, seed):
    """70/15/15 in recording order: test on a stretch of driving never seen in training."""
    idx = np.arange(len(y))
    return np.split(idx, [int(0.70 * len(y)), int(0.85 * len(y))])


# ---------------------------------------------------------------- training
def train(x, y, split, hidden, seed):
    """Adam + cross-entropy; stop when validation loss has not improved for PATIENCE epochs."""
    torch.manual_seed(seed)
    tr, va, _ = split
    mean, std = x[tr].mean(0), x[tr].std(0) + 1e-8  # training data only, so nothing leaks
    xt = torch.from_numpy((x - mean) / std).float()
    yt = torch.from_numpy(y).long()
    net = make_net(x.shape[1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, wait = float("inf"), None, 0
    history = {"train": [], "val": []}
    for _ in range(MAX_EPOCHS):
        order = torch.from_numpy(tr)[torch.randperm(len(tr))]
        for batch in order.split(BATCH):
            opt.zero_grad()
            loss_fn(net(xt[batch]), yt[batch]).backward()
            opt.step()
        with torch.no_grad():
            history["train"].append(loss_fn(net(xt[tr]), yt[tr]).item())
            val = loss_fn(net(xt[va]), yt[va]).item()
        history["val"].append(val)
        if val < best - 1e-4:
            best, best_state, wait = val, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, mean, std, history


# ---------------------------------------------------------------- metrics
def confusion(true, pred):
    m = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(m, (true, pred), 1)
    return m


def scores(true, pred):
    m = confusion(true, pred)
    tp = np.diag(m)
    precision = tp / np.maximum(m.sum(0), 1)
    recall = tp / np.maximum(m.sum(1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return tp.sum() / m.sum(), f1.mean(), precision, recall, f1


def knn(x, y, split, k=5):
    tr, _, te = split
    mean, std = x[tr].mean(0), x[tr].std(0) + 1e-8
    z = torch.from_numpy((x - mean) / std)
    near = torch.cdist(z[te], z[tr]).topk(k, largest=False).indices.numpy()
    return np.array([np.bincount(v, minlength=len(CLASSES)).argmax() for v in y[tr][near]])


def pct(values):
    return f"{100 * np.mean(values):.2f} ± {100 * np.std(values):.2f}"


# ---------------------------------------------------------------- steps
def explore():
    x, y = load(24)
    x4, _ = load(4)
    say("## 1. Dataset")
    say("UCI Wall-Following Robot Navigation Data (SCITOS G5 robot, ultrasound sensors).")
    say(f"{len(y)} samples, {x.shape[1]} sensors, {len(CLASSES)} classes, "
        f"{int(np.isnan(x).sum())} missing values, range {x.min():.2f} to {x.max():.2f}.")
    say(f"{100 * (x >= 5).mean():.1f}% of the 24-sensor readings are at or above 5.0 (the apparent range limit).")
    say(f"The class changes only {int((y[1:] != y[:-1]).sum())} times, so neighbouring samples are very alike.")
    say()
    # Thresholds found by searching the whole dataset: a description of the labels, not a model.
    front, side = load(2)[0].T
    rule = np.select([front <= 0.9005, side >= 0.9005, side <= 0.4945], [2, 3, 1], default=0)
    say(f"A fixed 3-threshold rule on the front and left distances (front <= 0.900: sharp right; else left >= 0.901: "
        f"slight left; else left <= 0.494: slight right; else forward) matches {100 * (rule == y).mean():.2f}% "
        "of the labels.")
    say()
    counts = np.bincount(y)
    table(["Class", "Samples", "Share %"],
          [(c, n, f"{100 * n / len(y):.2f}") for c, n in zip(CLASSES, counts)])
    names = ["front", "left", "right", "back"]
    table(["Simplified distance", "Min", "Mean", "Max", "Std"],
          [(n, *(f"{f(x4[:, i]):.3f}" for f in (np.min, np.mean, np.max, np.std)))
           for i, n in enumerate(names)])

    plt.figure(figsize=(7, 4))
    bars = plt.barh(CLASSES, counts, 0.6, color=COLOURS)
    plt.bar_label(bars, padding=4)
    plt.gca().invert_yaxis()
    plt.grid(axis="y", visible=False)
    plt.xlim(0, 1.12 * counts.max())
    plt.title("Class distribution (imbalanced)")
    plt.xlabel("samples")
    save_fig("class_distribution.png")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5), sharey=True)
    for i, ax in enumerate(axes):
        boxes = ax.boxplot([x4[y == c, i] for c in range(4)], showfliers=False, patch_artist=True, widths=0.6,
                           medianprops={"color": "white", "linewidth": 2})
        for c, colour in enumerate(COLOURS):
            boxes["boxes"][c].set(facecolor=colour, edgecolor=colour)
            for line in boxes["whiskers"][2 * c:2 * c + 2] + boxes["caps"][2 * c:2 * c + 2]:
                line.set(color=colour, linewidth=1.5)
        ax.grid(axis="x", visible=False)
        ax.set_xticklabels(["Fwd", "Slight R", "Sharp R", "Slight L"], fontsize=8)
        ax.set_title(f"{names[i]} distance")
    axes[0].set_ylabel("distance")
    save_fig("distances_by_class.png")


def choose_architecture():
    say("## 2. Choosing the architecture (24 sensors, validation data only)")
    x, y = load(24)
    rows, results = [], {}
    for hidden in CANDIDATES:
        f1s = []
        for seed in range(3):
            split = random_split(y, seed)
            net, mean, std, _ = train(x, y, split, hidden, seed)
            f1s.append(scores(y[split[1]], predict(net, mean, std, x[split[1]]))[1])
        n_params = sum(p.numel() for p in make_net(24, hidden).parameters())
        results[hidden] = np.mean(f1s)
        rows.append(("-".join(map(str, hidden)), n_params, pct(f1s)))
    table(["Hidden layers", "Parameters", "Validation macro-F1 %"], rows)
    best = max(results, key=results.get)
    spread = 100 * (max(results.values()) - min(results.values()))
    say(f"Chosen: hidden layers {'-'.join(map(str, best))} (highest mean validation macro-F1).")
    say(f"All candidates are within {spread:.2f} points of each other, so a bigger network does not "
        "clearly help here. Treat the choice as a reasonable one, not as proof that it is the best.")
    say()
    return best


def evaluate(hidden):
    say("## 3. Test results (5 seeds, mean ± standard deviation)")
    say("Random split = stratified 70/15/15. Time split = same ratios in recording order.")
    say()
    summary, chart, details, f1 = [], {}, {}, {}
    for n in SENSOR_SETS:
        x, y = load(n)
        for split_name, splitter, seeds in (("random", random_split, SEEDS), ("time", time_split, SEEDS)):
            runs = {"Majority class": [], "Linear (softmax regression)": [], "k-NN (k=5)": [], "MLP": []}
            for seed in seeds:
                split = splitter(y, seed)
                tr, _, te = split
                runs["Majority class"].append(scores(y[te], np.full(len(te), np.bincount(y[tr]).argmax())))
                runs["k-NN (k=5)"].append(scores(y[te], knn(x, y, split)))
                for label, layers in (("Linear (softmax regression)", ()), ("MLP", hidden)):
                    net, mean, std, history = train(x, y, split, layers, seed)
                    pred = predict(net, mean, std, x[te])
                    runs[label].append(scores(y[te], pred))
                    if label == "MLP" and split_name == "random" and seed == 0:
                        save_model(OUT / f"mlp_{n}.pt", net, layers, mean, std)
                        details[n] = (history, y[te], pred)
            for label, r in runs.items():
                f1[n, split_name, label] = 100 * np.mean([s[1] for s in r])
                summary.append((n, split_name, label, pct([s[0] for s in r]), pct([s[1] for s in r])))
                if split_name == "random":
                    chart.setdefault(label, []).append(100 * np.mean([s[1] for s in r]))
            print(f"  finished {n} sensors, {split_name} split", flush=True)
    table(["Sensors", "Split", "Model", "Accuracy %", "Macro-F1 %"], summary)
    say("What the numbers show (macro-F1 treats the 4 classes equally, which matters because they are imbalanced):")
    say()
    linear = "Linear (softmax regression)"
    for n in SENSOR_SETS:
        mlp = f1[n, "random", "MLP"]
        say(f"- {n} sensors: the MLP scores {mlp:.1f}%, against {f1[n, 'random', linear]:.1f}% for the linear model "
            f"and {f1[n, 'random', 'k-NN (k=5)']:.1f}% for k-NN. On the time split it scores "
            f"{f1[n, 'time', 'MLP']:.1f}% ({f1[n, 'time', 'MLP'] - mlp:+.1f} points).")
    say("- The gap between the linear model and the MLP is largest with 24 raw sensors, so the mapping from "
        "raw readings to actions is clearly non-linear.")
    say("- 2 or 4 simplified distances score higher than 24 raw readings. A likely reason is that taking the "
        "minimum over an arc already extracts the information that matters.")
    say("- Weakness: samples were taken 9 times a second, so a random split puts near-identical neighbours "
        "in both training and test. The time split is the stricter test.")
    say()

    plt.figure(figsize=(8, 4.5))
    pos = np.arange(len(SENSOR_SETS))
    for i, (label, values) in enumerate(chart.items()):
        colour = ["#c9c5d6", "#1aa7c0", "#e69500", "#5b3cc4"][i]  # the network gets the strong violet
        bars = plt.bar(pos + (i - 1.5) * 0.2, values, 0.2, label=label, color=colour, edgecolor="white", linewidth=1.5)
        plt.bar_label(bars, fmt="%.0f", fontsize=7)
    plt.xticks(pos, [f"{n} sensors" for n in SENSOR_SETS])
    plt.ylabel("test macro-F1 % (random split)")
    plt.ylim(0, 112)
    plt.legend(fontsize=7, ncol=4, loc="upper center")
    plt.grid(axis="x", visible=False)
    plt.title("Model comparison")
    save_fig("model_comparison.png")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, n in zip(axes, SENSOR_SETS):
        history = details[n][0]
        ax.plot(history["train"], color=COLOURS[0], lw=2, label="train")
        ax.plot(history["val"], color=COLOURS[3], lw=1.5, label="validation")
        ax.set(title=f"{n} sensors", xlabel="epoch", yscale="log")
        ax.legend()
    axes[0].set_ylabel("cross-entropy loss")
    save_fig("loss_curves.png")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, n in zip(axes, SENSOR_SETS):
        _, true, pred = details[n]
        m = confusion(true, pred)
        share = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(share, cmap=SHADES, vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, 4), minor=True)  # white gaps between the cells
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="white", linewidth=3)
        ax.tick_params(which="minor", length=0)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, m[i, j], ha="center", va="center", color="white" if share[i, j] > 0.5 else INK)
        short = ["Fwd", "Slight R", "Sharp R", "Slight L"]
        ax.set_xticks(range(4), short, fontsize=8)
        ax.set_yticks(range(4), short, fontsize=8)
        ax.set(title=f"{n} sensors", xlabel="predicted", ylabel="true")
    save_fig("confusion_matrices.png")

    say("## 4. Per-class results of the saved MLPs (random split, seed 0)")
    for n in SENSOR_SETS:
        history, true, pred = details[n]
        _, _, precision, recall, f1 = scores(true, pred)
        say(f"### {n} sensors (trained for {len(history['val'])} epochs)")
        table(["Class", "Precision %", "Recall %", "F1 %", "Test samples"],
              [(c, f"{100 * precision[i]:.1f}", f"{100 * recall[i]:.1f}", f"{100 * f1[i]:.1f}",
                int((true == i).sum())) for i, c in enumerate(CLASSES)])


def main():
    torch.set_num_threads(4)
    FIG.mkdir(parents=True, exist_ok=True)
    say("# Wall-following neural network: results")
    say()
    explore()
    hidden = choose_architecture()
    say(f"Training settings: Adam, learning rate {LR}, batch size {BATCH}, at most {MAX_EPOCHS} epochs, "
        f"early stopping after {PATIENCE} epochs without a better validation loss (best weights kept). "
        "Inputs are standardised with the training set's mean and standard deviation.")
    say()
    evaluate(hidden)
    (OUT / "results.md").write_text("\n".join(report) + "\n")
    print(f"\nSaved results.md, figures and models in {OUT}")


if __name__ == "__main__":
    main()
