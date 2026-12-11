# =============================================================================
# Bachelorarbeit | Embedded Vision auf dem ESP32-S3
# =============================================================================
#
# Arbeit:
#   Systematische Analyse der Trade-offs zwischen Eingangs- und
#   Modellquantisierung in einer CNN-basierten Embedded-Vision-Pipeline
#   auf einem ESP32-S3-Mikrocontroller
#
# Teilbereich:
#   Modellentwicklung
#
# Projektpfad:
#   03_Modellentwicklung/src/metrics.py
#
# Autor:    Oliver Braun
# GitHub:   https://github.com/olli-br
# Webseite: http://olli-br.de
# Jahr:     2026
#
# Copyright (c) 2026 Oliver Braun
# SPDX-License-Identifier: MIT
# Lizenztext: LICENSE im Hauptordner des Repositorys
# =============================================================================



from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from .dataset import METADATA_COLUMNS, STATE_ORDER, state_to_labels

CLASSES = ["screw", "nut", "washer"]

def _macro_f1_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = np.sum((y_true == 1) & (y_pred == 1), axis=0, dtype=np.int64)
    fp = np.sum((y_true == 0) & (y_pred == 1), axis=0, dtype=np.int64)
    fn = np.sum((y_true == 1) & (y_pred == 0), axis=0, dtype=np.int64)
    denominator = 2 * tp + fp + fn
    class_f1 = np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(denominator, dtype=np.float64),
        where=denominator != 0,
    )
    return float(class_f1.mean())

def evaluate_predictions(df: pd.DataFrame, probs: np.ndarray, threshold=0.5) -> dict:
    y = np.stack([state_to_labels(state) for state in df["state"]]).astype(int)
    y_pred = (probs >= threshold).astype(int)
    class_f1 = f1_score(y, y_pred, average=None, zero_division=0)
    class_precision = precision_score(y, y_pred, average=None, zero_division=0)
    class_recall = recall_score(y, y_pred, average=None, zero_division=0)
    exact = np.all(y == y_pred, axis=1)
    class_confusion = {}
    for i, class_name in enumerate(CLASSES):
        true = y[:, i]
        pred = y_pred[:, i]
        class_confusion[class_name] = {
            "tp": int(np.sum((true == 1) & (pred == 1))),
            "tn": int(np.sum((true == 0) & (pred == 0))),
            "fp": int(np.sum((true == 0) & (pred == 1))),
            "fn": int(np.sum((true == 1) & (pred == 0))),
        }
    true_state = np.asarray(
        ["S" + "".join(map(str, row.tolist())) for row in y], dtype=str
    )
    pred_state = np.asarray(
        ["S" + "".join(map(str, row.tolist())) for row in y_pred], dtype=str
    )
    per_state = {}
    state_confusion = {}
    for state in STATE_ORDER:
        mask = true_state == state
        per_state[state] = {
            "n": int(mask.sum()),
            "exact_match_recall": (
                float(np.mean(pred_state[mask] == state)) if mask.any() else None
            ),
        }
        counts = {predicted: int(np.sum(pred_state[mask] == predicted)) for predicted in STATE_ORDER}
        state_confusion[state] = counts
    return {
        "n_images": int(len(df)),
        "threshold": float(threshold),
        "macro_f1": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y, y_pred, average="micro", zero_division=0)),
        "exact_match_accuracy_8_states": float(exact.mean()),
        "class_f1": {c: float(v) for c, v in zip(CLASSES, class_f1)},
        "class_precision": {c: float(v) for c, v in zip(CLASSES, class_precision)},
        "class_recall": {c: float(v) for c, v in zip(CLASSES, class_recall)},
        "class_confusion": class_confusion,
        "true_positive_rate": {c: float(y[:, i].mean()) for i, c in enumerate(CLASSES)},
        "predicted_positive_rate": {c: float(y_pred[:, i].mean()) for i, c in enumerate(CLASSES)},
        "probability_mean": {c: float(probs[:, i].mean()) for i, c in enumerate(CLASSES)},
        "probability_std": {c: float(probs[:, i].std()) for i, c in enumerate(CLASSES)},
        "per_state": per_state,
        "state_confusion": state_confusion,
    }

def prediction_table(df, probs, name, threshold=0.5):
    columns = ["image_id", "state", "split", "group_id", "filename"]
    if "verification" in df.columns:
        columns.append("verification")
    columns += [name for name in METADATA_COLUMNS if name in df.columns]
    out = df[columns].copy().reset_index(drop=True)
    for i, class_name in enumerate(CLASSES):
        out[f"p_{class_name}"] = probs[:, i]
        out[f"pred_{class_name}"] = (probs[:, i] >= threshold).astype(int)
        out[f"true_{class_name}"] = out.state.map(lambda state: int(state[i + 1]))
    out["predicted_state"] = (
        "S"
        + out["pred_screw"].astype(str)
        + out["pred_nut"].astype(str)
        + out["pred_washer"].astype(str)
    )
    out["exact_match"] = (out["predicted_state"] == out["state"]).astype(int)
    out["configuration"] = name
    return out

LABEL_COLUMNS = ["true_screw", "true_nut", "true_washer"]
PRED_COLUMNS = ["pred_screw", "pred_nut", "pred_washer"]
PROB_COLUMNS = ["p_screw", "p_nut", "p_washer"]

def test_clusters(rows):
    scene = "S:" + rows["part_id"].astype(str) + "|" + rows["placement_id"].astype(str)
    group = "G:" + rows["group_id"].astype(str)
    return scene.where(rows["state"] != STATE_ORDER[0], group)

def crossed_seed_group_bootstrap(tables, contrasts, n_resamples, seed, threshold=0.5,
                                 ci_levels=(0.90, 0.95)):
    if n_resamples < 100:
        raise ValueError("Mindestens 100 Bootstrap-Ziehungen erforderlich")
    if len(tables) < 2:
        raise ValueError("Mindestens zwei Trainings-Seeds erforderlich")
    keys = sorted({(v, m) for terms in contrasts.values() for _, v, m in terms})
    key_index = {key: i for i, key in enumerate(keys)}
    group_reference = group_keys = group_indices = None
    counts_by_seed = []
    for run_seed, table in tables:
        required = {"input_variant", "method", "image_id", "state", "group_id", "split",
                    "part_id", "placement_id", *LABEL_COLUMNS, *PRED_COLUMNS, *PROB_COLUMNS}
        if not required.issubset(table.columns):
            raise ValueError(f"Bootstrap: fehlende Vorhersagespalten (Seed {run_seed})")
        if not table["split"].eq("test").all():
            raise ValueError(f"Bootstrap: Nicht-Testvorhersagen (Seed {run_seed})")
        matrix = None
        for index, (variant, method) in enumerate(keys):
            rows = table[(table.input_variant == variant) & (table.method == method)].copy()
            if rows.empty or rows.image_id.duplicated().any():
                raise ValueError(f"Bootstrap: fehlende/doppelte Bilder: Seed {run_seed}/{variant}/{method}")
            rows["image_id"] = rows["image_id"].astype(str)
            rows["group_id"] = rows["group_id"].astype(str)
            rows["cluster"] = test_clusters(rows)
            rows = rows.set_index("image_id").sort_index()
            obs = rows[["state", "cluster", *LABEL_COLUMNS]]
            if group_reference is None:
                group_reference = obs.copy()
                group_keys = [(state, cluster) for state in STATE_ORDER
                              for cluster in sorted(rows.loc[rows.state == state, "cluster"].unique())]
                if any(sum(state == s for s, _ in group_keys) < 2 for state in STATE_ORDER):
                    raise ValueError("Bootstrap: zu wenige Testeinheiten in mindestens einem Zustand")
                group_indices = [np.flatnonzero((rows.state == state).to_numpy() &
                                                (rows.cluster == cluster).to_numpy())
                                 for state, cluster in group_keys]
            elif not obs.equals(group_reference):
                raise ValueError(f"Bootstrap: unterschiedliche Testbilder/Gruppen: Seed {run_seed}/{variant}/{method}")
            truth = rows[LABEL_COLUMNS].to_numpy(dtype=np.int8)
            predicted = rows[PRED_COLUMNS].to_numpy(dtype=np.int8)
            probabilities = rows[PROB_COLUMNS].to_numpy(dtype=np.float64)
            expected_truth = np.asarray([[int(c) for c in state[1:]] for state in rows.state], dtype=np.int8)
            if (not np.array_equal(truth, expected_truth) or
                    not np.array_equal(predicted, (probabilities >= threshold).astype(np.int8))):
                raise ValueError(f"Bootstrap: Labels/Entscheidungen inkonsistent: Seed {run_seed}/{variant}/{method}")
            if matrix is None:
                matrix = np.empty((len(keys), len(group_keys), 3, 3), dtype=np.int32)
            for gi, image_indices in enumerate(group_indices):
                y, p = truth[image_indices], predicted[image_indices]
                matrix[index, gi, :, 0] = np.sum((y == 1) & (p == 1), axis=0)
                matrix[index, gi, :, 1] = np.sum((y == 0) & (p == 1), axis=0)
                matrix[index, gi, :, 2] = np.sum((y == 1) & (p == 0), axis=0)
        counts_by_seed.append(matrix)
    counts = np.stack(counts_by_seed, axis=0)
    n_seeds, _, n_groups = counts.shape[:3]
    strata = [np.asarray([i for i, (s, _) in enumerate(group_keys) if s == state], dtype=int)
              for state in STATE_ORDER]
    weights = {name: np.zeros(len(keys)) for name in contrasts}
    for name, terms in contrasts.items():
        for coefficient, variant, method in terms:
            weights[name][key_index[(variant, method)]] += float(coefficient)
    rng = np.random.default_rng(int(seed))
    values = {name: np.empty(n_resamples, dtype=np.float64) for name in contrasts}
    for start in range(0, n_resamples, 200):
        end = min(start + 200, n_resamples)
        batch = end - start
        group_weights = np.zeros((batch, n_groups), dtype=np.float64)
        for stratum in strata:
            n_units = len(stratum)
            sampled = rng.choice(stratum, size=(batch, n_units - 1), replace=True)
            for row in range(batch):
                group_weights[row] += (np.bincount(sampled[row], minlength=n_groups)
                                       * (n_units / (n_units - 1)))
        seed_samples = rng.integers(n_seeds, size=(batch, n_seeds - 1))
        seed_weights = np.empty((batch, n_seeds), dtype=np.float64)
        for row in range(batch):
            seed_weights[row] = np.bincount(seed_samples[row], minlength=n_seeds) / (n_seeds - 1)
        totals = np.einsum("bg,smgkt->bsmkt", group_weights, counts.astype(np.float64), optimize=True)
        tp, fp, fn = totals[..., 0], totals[..., 1], totals[..., 2]
        denominator = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, denominator, out=np.zeros_like(denominator),
                       where=denominator > 0).mean(axis=-1)
        for name, w in weights.items():
            per_seed = f1 @ w
            values[name][start:end] = (per_seed * seed_weights).sum(axis=1)
    point_counts = counts.sum(axis=2).astype(np.float64)
    tp, fp, fn = point_counts[..., 0], point_counts[..., 1], point_counts[..., 2]
    denom = 2 * tp + fp + fn
    point_f1 = np.divide(2 * tp, denom, out=np.zeros_like(denom), where=denom > 0).mean(axis=-1)
    result = {}
    for name, bootstrap in values.items():
        entry = {"point_estimate": float((point_f1 @ weights[name]).mean()),
                 "bootstrap_mean": float(bootstrap.mean()),
                 "bootstrap_resamples": int(n_resamples)}
        for level in ci_levels:
            tag = f"ci{int(round(level * 100))}"
            entry[f"{tag}_low"] = float(np.quantile(bootstrap, (1 - level) / 2))
            entry[f"{tag}_high"] = float(np.quantile(bootstrap, 1 - (1 - level) / 2))
        result[name] = entry
    return result

def classify_effect(ci90, ci95, margin):
    different = ci95[0] > 0 or ci95[1] < 0
    equivalent = -margin < ci90[0] and ci90[1] < margin
    relevant = different and (ci90[0] > margin or ci90[1] < -margin)
    if relevant:
        return "relevanter Unterschied"
    if different and equivalent:
        return "Unterschied nachweisbar, aber kleiner als die Relevanzschwelle"
    if equivalent:
        return "praktisch aequivalent"
    if different:
        return "Unterschied nachweisbar, Relevanz nicht ausgeschlossen"
    return "nicht entscheidbar"

def proper_scores(table):
    rows = []
    for (variant, method), group in table.groupby(["input_variant", "method"]):
        p = np.clip(group[PROB_COLUMNS].to_numpy(float), 1e-7, 1 - 1e-7)
        y = group[LABEL_COLUMNS].to_numpy(float)
        rows.append({"input_variant": variant, "method": method,
                     "bce": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
                     "brier": float(((p - y) ** 2).mean())})
    return pd.DataFrame(rows)

def decision_flips(table, variant, reference_method, other_method):
    a = table[(table.input_variant == variant) & (table.method == reference_method)]
    b = table[(table.input_variant == variant) & (table.method == other_method)]
    a = a.assign(image_id=a.image_id.astype(str)).set_index("image_id").sort_index()
    b = b.assign(image_id=b.image_id.astype(str)).set_index("image_id").sort_index()
    if not a.index.equals(b.index):
        raise ValueError(f"Ungepaarte Bilder: {variant} {reference_method}/{other_method}")
    da, db = a[PRED_COLUMNS].to_numpy(), b[PRED_COLUMNS].to_numpy()
    truth = a[LABEL_COLUMNS].to_numpy()
    correct_a, correct_b = da == truth, db == truth
    return {
        "input_variant": variant, "reference": reference_method, "compared": other_method,
        "label_decision_flip_rate": float((da != db).mean()),
        "state_prediction_change_rate": float((da != db).any(axis=1).mean()),
        "correct_to_wrong": int((correct_a & ~correct_b).sum()),
        "wrong_to_correct": int((~correct_a & correct_b).sum()),
        "mean_abs_probability_change": float(np.abs(a[PROB_COLUMNS].to_numpy() - b[PROB_COLUMNS].to_numpy()).mean()),
    }