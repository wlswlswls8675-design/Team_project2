import os
import sys
import math
import random
import argparse
import logging

# ----------------------------------------------------------------------
# Naive Bayes outlier detector (implemented from scratch, no ML library)
#
# Row layout of the CSV (index in `instance`):
#   0 date, 1 avg temp, 2 max temp, 3 min temp,
#   4 avg humidity, 5 max humidity, 6 min humidity, 7 power
# ----------------------------------------------------------------------

# Candidate features.  kind "num" -> Gaussian likelihood,
#                      kind "cat" -> categorical likelihood (Laplace smoothing)
# Each feature is f(instance, config) -> value.
def _month(r, c):
    return int(r[0][5:7])

def _discomfort_index(r, c=None):
    # Thom's discomfort index (summer heat stress from temperature + humidity)
    t, h = r[1], r[4]
    return 0.81 * t + 0.01 * h * (0.99 * t - 14.3) + 46.3

def _heat_power(r, c):
    # Interaction feature: (how far max temp is above `heat_base`) x power.
    # Naive Bayes assumes features are independent, so it cannot represent
    # "hot AND high power" by itself; this feature encodes that AND directly.
    return max(r[2] - c["heat_base"], 0.0) * r[7] / 100.0

FEATURES = {
    "tavg":     ("num", lambda r, c: r[1]),
    "tmax":     ("num", lambda r, c: r[2]),
    "tmin":     ("num", lambda r, c: r[3]),
    "havg":     ("num", lambda r, c: r[4]),
    "hmax":     ("num", lambda r, c: r[5]),
    "hmin":     ("num", lambda r, c: r[6]),
    "power":    ("num", lambda r, c: r[7]),
    "logpower": ("num", lambda r, c: math.log(r[7])),
    "di":       ("num", _discomfort_index),
    "trange":   ("num", lambda r, c: r[2] - r[3]),
    "hrange":   ("num", lambda r, c: r[5] - r[6]),
    "month":    ("cat", _month),
    "heat_power": ("num", _heat_power),
}

# Feature sets compared in experiment.py (reasons are in README.md)
FEATURE_SETS = {
    "A_weather": ["tavg", "tmax", "tmin", "havg", "hmax", "hmin"],
    "B_weather_power": ["tavg", "tmax", "tmin", "havg", "hmax", "hmin", "power"],
    "C_engineered": ["tmax", "di", "power", "trange", "month"],
    "D_interaction": ["tmax", "heat_power", "month"],
}

# Default configuration (values chosen by cross-validation on the TRAINING
# data only, see experiment.py)
DEFAULT_CONFIG = {
    "features": FEATURE_SETS["D_interaction"],
    "var_smoothing": 1e-3,   # fraction of the largest variance added to every variance
    "alpha": 1.0,            # Laplace smoothing for categorical features
    "threshold": 0.5,        # predict outlier when P(outlier | x) >= threshold
    "heat_base": 28.0,       # base temperature (C) of the heat_power feature
}

def _extract(instance, features, cfg):
    return [FEATURES[f][1](instance, cfg) for f in features]

def _log_gauss(x, mean, var):
    return -0.5 * (math.log(2 * math.pi * var) + (x - mean) ** 2 / var)

def training(instances, labels, config=None):
    """Estimate every probability needed by Naive Bayes from the training set.

    prior      P(y=c)       = N_c / N
    numeric    P(x_j|y=c)   = Normal(mean_{c,j}, var_{c,j})      (MLE)
    categoric  P(x_j=v|y=c) = (count_{c,j,v} + alpha) / (N_c + alpha * K_j)
    """
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)
    feats = cfg["features"]
    rows = [_extract(r, feats, cfg) for r in instances]
    n = len(rows)

    # variance floor: stops var -> 0 when a feature is nearly constant in a class
    floors = {}
    for j, f in enumerate(feats):
        if FEATURES[f][0] == "num":
            col = [r[j] for r in rows]
            mu = sum(col) / n
            floors[f] = cfg["var_smoothing"] * (sum((v - mu) ** 2 for v in col) / n) + 1e-9

    params = {"config": cfg, "classes": {}}
    for c in (0, 1):
        idx = [i for i in range(n) if labels[i] == c]
        nc = len(idx)
        cp = {"log_prior": math.log(max(nc, 1e-9) / n), "num": {}, "cat": {}}
        for j, f in enumerate(feats):
            col = [rows[i][j] for i in idx]
            if FEATURES[f][0] == "num":
                if nc == 0:
                    cp["num"][f] = (0.0, 1.0)
                    continue
                mu = sum(col) / nc
                var = sum((v - mu) ** 2 for v in col) / nc + floors[f]
                cp["num"][f] = (mu, var)
            else:
                values = sorted(set(rows[i][j] for i in range(n)))  # all seen categories
                k = len(values)
                counts = {v: 0 for v in values}
                for v in col:
                    counts[v] += 1
                denom = nc + cfg["alpha"] * k
                cp["cat"][f] = {
                    "log_p": {v: math.log(max((counts[v] + cfg["alpha"]) / denom, 1e-9)) for v in values},
                    "unseen": math.log(max(cfg["alpha"] / denom, 1e-9)),
                }
        params["classes"][c] = cp
    return params

def posterior_outlier(instance, parameters):
    """P(y=1 | x), computed in log space (log-sum-exp) to avoid underflow."""
    feats = parameters["config"]["features"]
    x = _extract(instance, feats, parameters["config"])
    logp = {}
    for c in (0, 1):
        cp = parameters["classes"][c]
        s = cp["log_prior"]
        for j, f in enumerate(feats):
            if FEATURES[f][0] == "num":
                mu, var = cp["num"][f]
                s += _log_gauss(x[j], mu, var)
            else:
                s += cp["cat"][f]["log_p"].get(x[j], cp["cat"][f]["unseen"])
        logp[c] = s
    m = max(logp.values())
    e0, e1 = math.exp(logp[0] - m), math.exp(logp[1] - m)
    return e1 / (e0 + e1)

def predict(instance, parameters):
    return 1 if posterior_outlier(instance, parameters) >= parameters["config"]["threshold"] else 0

# ----------------------------------------------------------------------
# Automated feature / model selection  (python bayes.py ... --auto)
#
# Uses ONLY the training data: stratified 5-fold cross-validation (CV) F1.
#   1. greedy forward feature selection over every candidate feature
#   2. coordinate-wise tuning of heat_base, var_smoothing, alpha, threshold
#   3. model selection among the hand-made feature sets A/B/C/D and the
#      automatically selected set; the best CV F1 wins (differences of
#      0.01 or less are noise on 365 rows, so the model with fewer features wins)
# ----------------------------------------------------------------------
HYPERPARAMETER_GRIDS = {
    "heat_base": [20, 22, 24, 26, 28, 30, 32],
    "var_smoothing": [1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    "alpha": [0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
    "threshold": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
}

def _f1(predictions, answers):
    tp = sum(1 for p, a in zip(predictions, answers) if p == 1 and a == 1)
    fp = sum(1 for p, a in zip(predictions, answers) if p == 1 and a == 0)
    fn = sum(1 for p, a in zip(predictions, answers) if p == 0 and a == 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0

def _stratified_folds(labels, k=5, seed=0):
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]
    for c in (0, 1):
        idx = [i for i, y in enumerate(labels) if y == c]
        rng.shuffle(idx)
        for n, i in enumerate(idx):
            folds[n % k].append(i)
    return folds

def cv_f1(instances, labels, config, k=5):
    """Mean F1 over k stratified folds of the training data."""
    scores = []
    for fold in _stratified_folds(labels, k):
        held = set(fold)
        tr = [i for i in range(len(labels)) if i not in held]
        params = training([instances[i] for i in tr], [labels[i] for i in tr], config)
        preds = [predict(instances[i], params) for i in fold]
        scores.append(_f1(preds, [labels[i] for i in fold]))
    return sum(scores) / len(scores)

def _tune_hyperparameters(instances, labels, features):
    cfg = dict(DEFAULT_CONFIG)
    cfg["features"] = list(features)
    for hp in ("heat_base", "var_smoothing", "alpha", "threshold"):
        if hp == "heat_base" and "heat_power" not in features:
            continue
        if hp == "alpha" and "month" not in features:
            continue
        grid = HYPERPARAMETER_GRIDS[hp]
        scores = [cv_f1(instances, labels, dict(cfg, **{hp: g})) for g in grid]
        best = max(range(len(grid)), key=lambda i: scores[i])
        cur = [i for i, g in enumerate(grid) if g == cfg[hp]]
        if cur and scores[cur[0]] >= scores[best] - 0.01:
            best = cur[0]  # keep the default when the gain is only noise
        cfg[hp] = grid[best]
    return cfg

def _forward_selection(instances, labels):
    base = dict(DEFAULT_CONFIG)
    chosen, best = [], -1.0
    while True:
        scored = [(cv_f1(instances, labels, dict(base, features=chosen + [f])), f)
                  for f in FEATURES if f not in chosen]
        if not scored:
            break
        score, feat = max(scored)
        if score <= best + 1e-4:
            break
        chosen.append(feat)
        best = score
    return chosen

def auto_configure(instances, labels):
    """Choose features and hyperparameters automatically (training data only)."""
    candidates = dict(FEATURE_SETS)
    selected = _forward_selection(instances, labels)
    candidates["auto_selected"] = selected
    logging.info("[auto] forward-selected features: {}".format(selected))

    results = []
    for name, feats in candidates.items():
        cfg = _tune_hyperparameters(instances, labels, feats)
        score = cv_f1(instances, labels, cfg)
        results.append((name, score, cfg))
        logging.info("[auto] {:16s} CV F1 = {:.3f}".format(name, score))

    top = max(r[1] for r in results)
    close = [r for r in results if r[1] >= top - 0.01]
    name, score, cfg = min(close, key=lambda r: (len(r[2]["features"]), -r[1]))
    logging.info("[auto] chosen model: {} (CV F1 = {:.3f})".format(name, score))
    logging.info("[auto] config: {}".format(cfg))
    return cfg

def report(predictions, answers):
    if len(predictions) != len(answers):
        logging.error("The lengths of two arguments should be same")
        sys.exit(1)

    # accuracy
    correct = 0
    for idx in range(len(predictions)):
        if predictions[idx] == answers[idx]:
            correct += 1
    accuracy = round(correct / len(answers), 2) * 100

    # precision
    tp = 0
    fp = 0
    for idx in range(len(predictions)):
        if predictions[idx] == 1:
            if answers[idx] == 1:
                tp += 1
            else:
                fp += 1
    precision = round(tp / (tp + fp), 2) * 100 if tp + fp else 0.0

    # recall
    tp = 0
    fn = 0
    for idx in range(len(answers)):
        if answers[idx] == 1:
            if predictions[idx] == 1:
                tp += 1
            else:
                fn += 1
    recall = round(tp / (tp + fn), 2) * 100 if tp + fn else 0.0

    logging.info("accuracy: {}%".format(accuracy))
    logging.info("precision: {}%".format(precision))
    logging.info("recall: {}%".format(recall))

def load_raw_data(fname):
    instances = []
    labels = []
    with open(fname, "r") as f:
        f.readline()
        for line in f:
            tmp = line.strip().split(", ")
            tmp[1] = float(tmp[1])
            tmp[2] = float(tmp[2])
            tmp[3] = float(tmp[3])
            tmp[4] = float(tmp[4])
            tmp[5] = int(tmp[5])
            tmp[6] = int(tmp[6])
            tmp[7] = float(tmp[7])
            tmp[8] = int(tmp[8])
            instances.append(tmp[:-1])
            labels.append(tmp[-1])
    return instances, labels

def run(train_file, test_file, auto=False):
    # training phase
    instances, labels = load_raw_data(train_file)
    logging.debug("instances: {}".format(instances))
    logging.debug("labels: {}".format(labels))
    if auto:
        parameters = training(instances, labels, auto_configure(instances, labels))
    else:
        parameters = training(instances, labels)

    # testing phase
    instances, labels = load_raw_data(test_file)
    predictions = []
    for instance in instances:
        result = predict(instance, parameters)

        if result not in [0, 1]:
            logging.error("The result must be either 0 or 1")
            sys.exit(1)

        predictions.append(result)
    
    # report
    report(predictions, labels)

def command_line_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--training", required=True, metavar="<file path to the training dataset>", help="File path of the training dataset", default="training.csv")
    parser.add_argument("-u", "--testing", required=True, metavar="<file path to the testing dataset>", help="File path of the testing dataset", default="testing.csv")
    parser.add_argument("-a", "--auto", action="store_true", help="Select features and hyperparameters automatically (cross-validation on the training data)")
    parser.add_argument("-l", "--log", help="Log level (DEBUG/INFO/WARNING/ERROR/CRITICAL)", type=str, default="INFO")

    args = parser.parse_args()
    return args

def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)

    if not os.path.exists(args.training):
        logging.error("The training dataset does not exist: {}".format(args.training))
        sys.exit(1)

    if not os.path.exists(args.testing):
        logging.error("The testing dataset does not exist: {}".format(args.testing))
        sys.exit(1)

    run(args.training, args.testing, args.auto)

if __name__ == "__main__":
    main()
