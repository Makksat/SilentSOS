"""Train and evaluate the distress-pose classifier on cached HaGRIDv2 landmarks.

    .venv/bin/python -m silentsos_service.distress.train_eval [--data data/hagrid] [--out models]

Prints and writes metrics JSON (no landmarks). Splits are HaGRID's own, which are
by subject; users that appear in both train and val/test are removed from train.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..core.hand_geometry import HandLandmark, classify_hand_geometry
from .features import normalize
from .hagrid import OTHER, chirality, load_cache
from .model import CLASSES, PoseModel, train

TARGETS = (0, 1, 2)
RULE_POSE_TO_CLASS = {"open-palm": 0, "thumb-folded": 1, "closed-fist": 2}
SERVICE_DIR = Path(__file__).resolve().parents[2]


def featurize(pts: np.ndarray, x_scale: np.ndarray | float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    p = pts.astype(np.float64).copy()
    p[:, :, 0] *= np.broadcast_to(x_scale, (len(p),))[:, None]
    feats = [normalize(h) for h in p]
    keep = np.array([f is not None for f in feats])
    return np.array([f for f in feats if f is not None]), keep


def sample_train(data: dict, exclude_users: set[str], rng, cap_target: int, cap_other: int) -> np.ndarray:
    user_ids = data["user_ids"]
    banned = np.isin(user_ids[data["user"]], list(exclude_users))
    chosen = []
    for g in range(len(data["gesture_names"])):
        idx = np.flatnonzero((data["gesture"] == g) & ~banned)
        if len(idx):
            cap = cap_target if data["cls"][idx[0]] != OTHER else cap_other
            chosen.append(rng.permutation(idx)[:cap])
    return np.concatenate(chosen)


def augment(pts: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    """Mirror every hand (both hands as equals) and jitter the pixel aspect ratio."""
    both = np.concatenate([pts, pts * np.array([-1.0, 1.0])])
    x_scale = np.exp(rng.uniform(np.log(0.75), np.log(1.33), len(both)))
    return both, x_scale


def rule_predict(pts: np.ndarray) -> np.ndarray:
    out = np.full(len(pts), OTHER, dtype=np.int8)
    for i, hand in enumerate(pts):
        result = classify_hand_geometry([HandLandmark(float(x), float(y), None) for x, y in hand])
        out[i] = RULE_POSE_TO_CLASS.get(result.pose, OTHER)
    return out


def report(y: np.ndarray, pred: np.ndarray, data: dict, mask_idx: np.ndarray) -> dict:
    n = len(CLASSES)
    confusion = np.zeros((n, n), dtype=int)
    np.add.at(confusion, (y, pred), 1)
    per_class = {}
    for c in range(n):
        tp = confusion[c, c]
        per_class[CLASSES[c]] = {
            "precision": round(float(tp / max(confusion[:, c].sum(), 1)), 4),
            "recall": round(float(tp / max(confusion[c].sum(), 1)), 4),
            "support": int(confusion[c].sum()),
        }
    hands = data["pts"][mask_idx]
    side = chirality(hands)
    by_side = {}
    for s, name in ((1, "mirror_A"), (-1, "mirror_B")):
        m = side == s
        by_side[name] = {CLASSES[c]: round(float((pred[m & (y == c)] == c).mean()), 4) for c in TARGETS if (m & (y == c)).any()}
        other = m & (y == OTHER)
        by_side[name]["false_alarm_on_other"] = round(float(np.isin(pred[other], TARGETS).mean()), 4)
    names = data["gesture_names"]
    gesture = data["gesture"][mask_idx]
    false_alarms = {}
    for g in np.unique(gesture[y == OTHER]):
        m = gesture == g
        false_alarms[names[g]] = {CLASSES[c]: round(float((pred[m] == c).mean()), 4) for c in TARGETS}
    groups = {}
    for key, label_key in (("race", "races"), ("gender", "genders")):
        values = data[key][mask_idx]
        groups[key] = {}
        for v in np.unique(values):
            m = (values == v) & np.isin(y, TARGETS)
            if m.sum() >= 200:
                groups[key][str(data[label_key][v])] = {
                    "target_recall": round(float((pred[m] == y[m]).mean()), 4), "n": int(m.sum())}
    other = y == OTHER
    return {
        "accuracy": round(float((pred == y).mean()), 4),
        "macro_f1_targets": round(float(np.mean([
            2 * per_class[CLASSES[c]]["precision"] * per_class[CLASSES[c]]["recall"]
            / max(per_class[CLASSES[c]]["precision"] + per_class[CLASSES[c]]["recall"], 1e-9) for c in TARGETS])), 4),
        "false_alarm_on_other": round(float(np.isin(pred[other], TARGETS).mean()), 4),
        "per_class": per_class,
        "confusion_rows_true_cols_pred": confusion.tolist(),
        "by_mirror_side": by_side,
        "false_alarm_by_negative_gesture": false_alarms,
        "target_recall_by_group_auto_labels": groups,
    }


def thresholded(proba: np.ndarray, threshold: float) -> np.ndarray:
    pred = proba.argmax(axis=1)
    pred[(pred != OTHER) & (proba.max(axis=1) < threshold)] = OTHER
    return pred


def latency_ms(fn, sample, repeats=2000) -> dict:
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn(sample)
        times.append((time.perf_counter() - t) * 1000)
    return {"p50": round(float(np.percentile(times, 50)), 4), "p95": round(float(np.percentile(times, 95)), 4)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=SERVICE_DIR / "data" / "hagrid")
    ap.add_argument("--out", type=Path, default=SERVICE_DIR / "models")
    ap.add_argument("--cap-target", type=int, default=30000)
    ap.add_argument("--cap-other", type=int, default=6000)
    ap.add_argument("--hidden", type=int, nargs="+", default=[0, 16, 32, 64])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)

    tr, va, te = (load_cache(args.data / f"landmarks_{s}.npz") for s in ("train", "val", "test"))
    held_out_users = set(map(str, va["user_ids"])) | set(map(str, te["user_ids"]))
    idx = sample_train(tr, held_out_users, rng, args.cap_target, args.cap_other)
    pts, xs = augment(tr["pts"][idx], rng)
    x_train, keep = featurize(pts, xs)
    y_train = np.concatenate([tr["cls"][idx], tr["cls"][idx]])[keep].astype(int)
    counts = np.bincount(y_train, minlength=len(CLASSES))
    class_weights = counts.sum() / (len(CLASSES) * np.maximum(counts, 1))
    print(f"train hands {len(idx)} (x2 mirrored), class counts {counts.tolist()}", flush=True)

    x_val, keep_val = featurize(va["pts"])
    y_val = va["cls"][keep_val].astype(int)
    candidates = []
    for hidden in args.hidden:
        t0 = time.monotonic()
        model = train(x_train, y_train, hidden=hidden, epochs=args.epochs, seed=args.seed, class_weights=class_weights)
        val = report(y_val, model.predict(x_val), va, np.flatnonzero(keep_val))
        print(f"hidden={hidden:3d} params={model.n_params():6d} val macroF1={val['macro_f1_targets']} "
              f"false_alarm_on_other={val['false_alarm_on_other']} ({time.monotonic() - t0:.0f} s)", flush=True)
        candidates.append((val["macro_f1_targets"], -model.n_params(), hidden, model))
    best_f1 = max(c[0] for c in candidates)
    # Smallest model within 0.5 point of the best validation macro-F1.
    _, _, hidden, model = max(c for c in candidates if c[0] >= best_f1 - 0.005)

    x_test, keep_test = featurize(te["pts"])
    test_idx = np.flatnonzero(keep_test)
    y_test = te["cls"][keep_test].astype(int)
    proba = model.predict_proba(x_test)
    val_proba = model.predict_proba(x_val)
    thresholds = {}
    for th in (0.5, 0.7, 0.8, 0.9, 0.95):
        v = report(y_val, thresholded(val_proba, th), va, np.flatnonzero(keep_val))
        thresholds[str(th)] = {"val_macro_f1": v["macro_f1_targets"], "val_false_alarm_on_other": v["false_alarm_on_other"],
                               "val_recall": {c: v["per_class"][c]["recall"] for c in CLASSES[:3]}}
    rule_pred = rule_predict(te["pts"][test_idx])
    sample = te["pts"][test_idx[0]].astype(np.float64)
    metrics = {
        "dataset": "HaGRIDv2 annotations (MediaPipe landmarks), splits by subject",
        "train_hands": int(len(idx)), "test_hands": int(len(test_idx)), "test_users": int(len(te["user_ids"])),
        "selected_hidden": hidden, "params": model.n_params(),
        "validation_candidates": [{"hidden": c[2], "val_macro_f1": c[0], "params": -c[1]} for c in candidates],
        "model_test_argmax": report(y_test, proba.argmax(axis=1), te, test_idx),
        "model_test_threshold_0.8": report(y_test, thresholded(proba, 0.8), te, test_idx),
        "rule_test": report(y_test, rule_pred, te, test_idx),
        "val_threshold_sweep": thresholds,
        "latency_ms_one_hand": {
            "model_features_plus_predict": latency_ms(lambda h: model.predict_proba(normalize(h)), sample),
            "rule_classify_hand_geometry": latency_ms(
                lambda h: classify_hand_geometry([HandLandmark(float(x), float(y), None) for x, y in h]), sample, 500),
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    model.meta = {"trained_on": "HaGRIDv2 annotations", "hidden": hidden, "seed": args.seed,
                  "license_note": "derived from HaGRID, see NOTICE.md (CC BY-SA 4.0 style)"}
    model.save(args.out / "distress_pose_mlp.json")
    (args.out / "distress_pose_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    for name in ("model_test_argmax", "model_test_threshold_0.8", "rule_test"):
        m = metrics[name]
        print(name, "acc", m["accuracy"], "macroF1", m["macro_f1_targets"], "false_alarm_on_other", m["false_alarm_on_other"],
              {c: (v["precision"], v["recall"]) for c, v in m["per_class"].items()})
    print("latency", metrics["latency_ms_one_hand"])


if __name__ == "__main__":
    main()
