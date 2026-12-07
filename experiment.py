"""
Experiments for Project 2-1 (feature sets, hyperparameter tuning, automated
feature selection).  All model/feature choices are made with stratified 5-fold
cross-validation on training.csv ONLY; testing.csv is used once at the end.

  python experiment.py -t training.csv -u testing.csv -o results
"""
import argparse
import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bayes


def metrics(pred, ans):
    tp = sum(1 for p, a in zip(pred, ans) if p == 1 and a == 1)
    fp = sum(1 for p, a in zip(pred, ans) if p == 1 and a == 0)
    fn = sum(1 for p, a in zip(pred, ans) if p == 0 and a == 1)
    tn = len(ans) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": (tp + tn) / len(ans), "precision": prec, "recall": rec,
            "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def stratified_folds(labels, k=5, seed=0):
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for c in (0, 1):
        idx = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(idx)
        for n, i in enumerate(idx):
            folds[n % k].append(i)
    return folds


def cv_f1(X, y, config, k=5):
    """Mean F1 over stratified k folds (training data only)."""
    scores = []
    for fold in stratified_folds(y, k):
        held = set(fold)
        tr = [i for i in range(len(y)) if i not in held]
        params = bayes.training([X[i] for i in tr], [y[i] for i in tr], config)
        pred = [bayes.predict(X[i], params) for i in fold]
        scores.append(metrics(pred, [y[i] for i in fold])["f1"])
    return sum(scores) / len(scores)


def test_eval(Xtr, ytr, Xte, yte, config):
    params = bayes.training(Xtr, ytr, config)
    return metrics([bayes.predict(r, params) for r in Xte], yte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-t", "--training", default="training.csv")
    ap.add_argument("-u", "--testing", default="testing.csv")
    ap.add_argument("-o", "--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    Xtr, ytr = bayes.load_raw_data(a.training)
    Xte, yte = bayes.load_raw_data(a.testing)
    base = {"var_smoothing": 1e-3, "alpha": 1.0, "threshold": 0.5, "heat_base": 28.0}
    report = {}

    # ---- 1. compare feature sets (CV on training) -----------------------
    print("== Feature sets: 5-fold CV F1 on training ==")
    for name, feats in bayes.FEATURE_SETS.items():
        s = cv_f1(Xtr, ytr, dict(base, features=feats))
        report[f"cv_{name}"] = s
        print(f"  {name:18s} {s:.3f}")

    # ---- 2. hyperparameter sweeps --------------------------------------
    grids = {
        "var_smoothing": [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
        "alpha": [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
        "threshold": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "heat_base": [20, 22, 24, 26, 28, 30, 32],
    }
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for ax, (hp, grid) in zip(axes, grids.items()):
        for name, feats in bayes.FEATURE_SETS.items():
            ys = [cv_f1(Xtr, ytr, dict(base, features=feats, **{hp: g})) for g in grid]
            ax.plot(range(len(grid)), ys, marker="o", label=name)
            report[f"sweep_{hp}_{name}"] = dict(zip(map(str, grid), ys))
        ax.set_xticks(range(len(grid)))
        ax.set_xticklabels([f"{g:g}" for g in grid], rotation=45)
        ax.set_xlabel(hp)
        ax.set_ylabel("5-fold CV F1 (training)")
        ax.set_title(f"F1 vs {hp}")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "hyperparameter_tuning.png"), dpi=150)
    plt.close()

    # ---- 3. automated feature selection (greedy forward, CV F1) ---------
    cand = list(bayes.FEATURES.keys())
    chosen, best, hist = [], -1.0, []
    while True:
        scored = [(cv_f1(Xtr, ytr, dict(base, features=chosen + [c])), c)
                  for c in cand if c not in chosen]
        if not scored:
            break
        s, c = max(scored)
        if s <= best + 1e-4:
            break
        chosen.append(c)
        best = s
        hist.append((c, s))
    print("== Auto feature selection ==", chosen, f"CV F1={best:.3f}")
    report["auto_selected"] = {"features": chosen, "cv_f1": best, "steps": hist}
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(hist) + 1), [h[1] for h in hist], marker="o")
    plt.xticks(range(1, len(hist) + 1), [h[0] for h in hist], rotation=45, ha="right")
    plt.ylabel("5-fold CV F1 (training)")
    plt.title("Greedy forward feature selection")
    plt.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "feature_selection.png"), dpi=150)
    plt.close()

    # ---- 4. tune var_smoothing/alpha/threshold for each set (CV only) ---
    sets = dict(bayes.FEATURE_SETS)
    sets["auto_selected"] = chosen
    tuned = {}
    print("== Tuned configs (CV) and final TEST results ==")
    for name, feats in sets.items():
        cfg = dict(base, features=feats)
        for hp in ("heat_base", "var_smoothing", "alpha", "threshold"):  # coordinate-wise
            if hp == "alpha" and "month" not in feats:
                continue
            if hp == "heat_base" and "heat_power" not in feats:
                continue
            scores = [cv_f1(Xtr, ytr, dict(cfg, **{hp: g})) for g in grids[hp]]
            best_i = max(range(len(scores)), key=lambda i: scores[i])
            # differences <= 0.01 CV-F1 are noise on 365 rows: keep the current value
            cur = [i for i, g in enumerate(grids[hp]) if g == cfg[hp]]
            if cur and scores[cur[0]] >= scores[best_i] - 0.01:
                best_i = cur[0]
            cfg[hp] = grids[hp][best_i]
        tuned[name] = cfg
        cv = cv_f1(Xtr, ytr, cfg)
        r = test_eval(Xtr, ytr, Xte, yte, cfg)
        report[f"final_{name}"] = {"config": cfg, "cv_f1": cv, "test": r}
        print(f"  {name:18s} CV F1={cv:.3f} | TEST acc={r['accuracy']:.3f} "
              f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
              f"(TP={r['tp']} FP={r['fp']} FN={r['fn']} TN={r['tn']})")
        print(f"      config: {cfg}")

    # ---- 5. ablation: is `month` / `power` doing the work? --------------
    print("== Ablation on D_interaction (CV F1) ==")
    for drop in bayes.FEATURE_SETS["D_interaction"]:
        feats = [f for f in bayes.FEATURE_SETS["D_interaction"] if f != drop]
        s = cv_f1(Xtr, ytr, dict(tuned["D_interaction"], features=feats))
        report[f"ablate_{drop}"] = s
        print(f"  without {drop:8s} {s:.3f}")

    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)


if __name__ == "__main__":
    main()
