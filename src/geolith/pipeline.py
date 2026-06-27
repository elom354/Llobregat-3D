from __future__ import annotations

import argparse
import hashlib
import json
import math
import ssl
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    log_loss,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier


RAW_URL = "https://raw.githubusercontent.com/dcabezas98/stratigraphic-3D-modelling/main/data/data.csv"
COMMITS_URL = (
    "https://api.github.com/repos/dcabezas98/stratigraphic-3D-modelling/"
    "commits?path=data/data.csv&per_page=1"
)
CLASS_MAP = {
    "arcillas y limos": "clay_silt",
    "arenas": "sand",
    "gravillas y gravas": "gravel",
}
CLASSES = ["clay_silt", "sand", "gravel"]
CLASS_COLORS = {"clay_silt": "#7b6d8d", "sand": "#d8b365", "gravel": "#5ab4ac"}
STRATEGIES = ["random", "distance", "entropy", "evi"]


@dataclass
class Config:
    seed: int = 42
    outer_repeats: int = 3
    ensemble_size: int = 5
    grid_xy: int = 28
    grid_z: int = 18
    base_fraction: float = 0.6
    budgets: tuple[int, ...] = (5, 10, 20)
    output_dir: Path = Path("outputs")


def fetch_url(url: str) -> bytes:
    req = Request(url, headers={"User-Agent": "llobregat-reproducible-study"})
    try:
        with urlopen(req, timeout=40) as response:
            return response.read()
    except URLError:
        context = ssl._create_unverified_context()
        with urlopen(req, timeout=40, context=context) as response:
            return response.read()


def download_data(out: Path) -> tuple[Path, dict]:
    out.mkdir(parents=True, exist_ok=True)
    raw = fetch_url(RAW_URL)
    path = out / "data" / "raw" / "llobregat_data.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    try:
        commit = json.loads(fetch_url(COMMITS_URL).decode("utf-8"))[0]["sha"]
    except Exception:
        commit = "unavailable"
    manifest = {
        "data_download_url": RAW_URL,
        "repository": "https://github.com/dcabezas98/stratigraphic-3D-modelling",
        "repository_commit_sha": commit,
        "file_sha256": sha,
        "utc_download_timestamp": datetime.now(timezone.utc).isoformat(),
        "local_raw_copy": str(path),
    }
    (out / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path, manifest


def load_clean_data(path: Path, out: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    required = ["Codi", "UTM_X", "UTM_Y", "Cota", "Clase"]
    clean = raw.dropna(subset=required).copy()
    clean = clean[clean["Clase"].isin(CLASS_MAP)].copy()
    clean["lithology"] = clean["Clase"].map(CLASS_MAP)
    clean["class_id"] = pd.Categorical(clean["lithology"], categories=CLASSES).codes
    clean[["UTM_X", "UTM_Y", "Cota"]] = clean[["UTM_X", "UTM_Y", "Cota"]].astype(float)
    quality = {
        "raw_rows": int(len(raw)),
        "valid_model_rows": int(len(clean)),
        "unique_boreholes": int(clean["Codi"].nunique()),
        "coordinate_ranges": {
            "UTM_X": [float(clean["UTM_X"].min()), float(clean["UTM_X"].max())],
            "UTM_Y": [float(clean["UTM_Y"].min()), float(clean["UTM_Y"].max())],
            "Cota": [float(clean["Cota"].min()), float(clean["Cota"].max())],
        },
        "missing_value_counts": raw.isna().sum().astype(int).to_dict(),
        "records_per_original_lithology": raw["Clase"].value_counts(dropna=False).astype(int).astype(str).to_dict(),
        "records_per_standard_lithology": clean["lithology"].value_counts().astype(int).to_dict(),
        "borehole_records_summary": clean.groupby("Codi").size().describe().to_dict(),
        "class_imbalance": {
            "majority_fraction": float(clean["lithology"].value_counts(normalize=True).max()),
            "minority_fraction": float(clean["lithology"].value_counts(normalize=True).min()),
        },
        "duplicate_records": int(clean.duplicated(subset=required).sum()),
        "spatial_distribution_of_boreholes": clean.groupby("Codi")[["UTM_X", "UTM_Y"]]
        .first()
        .describe()
        .to_dict(),
    }
    (out / "data_quality_report.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    return clean


def entropy_normalized(proba: np.ndarray) -> np.ndarray:
    p = np.clip(proba, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1) / math.log(p.shape[1])


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(values), np.nanmax(values)
    if not np.isfinite(lo) or np.isclose(lo, hi):
        return np.zeros_like(values, dtype=float)
    return (values - lo) / (hi - lo)


def evi_score(entropy: np.ndarray, distance: np.ndarray) -> np.ndarray:
    h = minmax(entropy)
    d = minmax(distance)
    return h * (0.5 + 0.5 * d)


def transform_xyz(df_or_array, center: np.ndarray, scale: np.ndarray, anisotropy: float) -> np.ndarray:
    arr = df_or_array[["UTM_X", "UTM_Y", "Cota"]].to_numpy(float) if isinstance(df_or_array, pd.DataFrame) else np.asarray(df_or_array, float)
    x = (arr - center) / scale
    x[:, 2] *= anisotropy
    return x


def fit_knn(train: pd.DataFrame, n_neighbors: int, anisotropy: float) -> tuple[KNeighborsClassifier, np.ndarray, np.ndarray]:
    coords = train[["UTM_X", "UTM_Y", "Cota"]].to_numpy(float)
    center = coords.mean(axis=0)
    scale = np.maximum(np.ptp(coords, axis=0), 1.0)
    x = transform_xyz(coords, center, scale, anisotropy)
    n = min(n_neighbors, len(train))
    model = KNeighborsClassifier(n_neighbors=n, weights="distance")
    model.fit(x, train["class_id"].to_numpy())
    return model, center, scale


def predict_knn(model_pack, points: np.ndarray) -> np.ndarray:
    model, center, scale, anisotropy = model_pack
    proba = model.predict_proba(transform_xyz(points, center, scale, anisotropy))
    full = np.zeros((len(points), len(CLASSES)))
    full[:, model.classes_.astype(int)] = proba
    return full


def tune_hyperparameters(train: pd.DataFrame, seed: int) -> tuple[int, float]:
    groups = train["Codi"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_idx, va_idx = next(splitter.split(train, train["class_id"], groups))
    tr, va = train.iloc[tr_idx], train.iloc[va_idx]
    best = (-np.inf, 5, 10.0)
    for n in [3, 5, 9, 15]:
        for a in [1.0, 5.0, 10.0, 20.0, 40.0]:
            model, center, scale = fit_knn(tr, n, a)
            proba = predict_knn((model, center, scale, a), va[["UTM_X", "UTM_Y", "Cota"]].to_numpy())
            pred = proba.argmax(axis=1)
            score = balanced_accuracy_score(va["class_id"], pred)
            if score > best[0]:
                best = (score, n, a)
    return best[1], best[2]


def ensemble_predict(train: pd.DataFrame, points: np.ndarray, n_neighbors: int, anisotropy: float, seed: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    boreholes = train["Codi"].drop_duplicates().to_numpy()
    members = []
    sample_n = max(3, int(0.8 * len(boreholes)))
    for _ in range(size):
        chosen = rng.choice(boreholes, size=sample_n, replace=False)
        sub = train[train["Codi"].isin(chosen)]
        model, center, scale = fit_knn(sub, n_neighbors, anisotropy)
        members.append(predict_knn((model, center, scale, anisotropy), points))
    stack = np.stack(members, axis=0)
    return stack.mean(axis=0), stack.var(axis=0).mean(axis=1)


def make_spatial_blocks(df: pd.DataFrame, n_x: int = 4, n_y: int = 4) -> pd.Series:
    bh = df.groupby("Codi")[["UTM_X", "UTM_Y"]].first()
    xbins = pd.qcut(bh["UTM_X"], q=n_x, labels=False, duplicates="drop")
    ybins = pd.qcut(bh["UTM_Y"], q=n_y, labels=False, duplicates="drop")
    block = (xbins.astype(str) + "_" + ybins.astype(str)).rename("block")
    return df["Codi"].map(block).astype(str)


def outer_split(df: pd.DataFrame, repeat: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    bh = df.groupby("Codi").agg(UTM_X=("UTM_X", "first"), UTM_Y=("UTM_Y", "first"))
    tmp = bh.reset_index()
    tmp["block"] = make_spatial_blocks(df).groupby(df["Codi"]).first().values
    blocks = tmp["block"].drop_duplicates().sample(frac=1, random_state=seed + repeat).to_list()
    for b in blocks:
        test_codes = tmp.loc[tmp["block"] == b, "Codi"]
        train = df[~df["Codi"].isin(test_codes)]
        test = df[df["Codi"].isin(test_codes)]
        if train["class_id"].nunique() == len(CLASSES) and test["class_id"].nunique() >= 2 and len(test) > 100:
            return train.copy(), test.copy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + repeat)
    tr, te = next(splitter.split(df, df["class_id"], df["Codi"]))
    return df.iloc[tr].copy(), df.iloc[te].copy()


def split_base_candidate(train: pd.DataFrame, seed: int, base_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    codes = train["Codi"].drop_duplicates().to_numpy()
    rng.shuffle(codes)
    n_base = max(10, int(base_fraction * len(codes)))
    for n in range(n_base, len(codes) - 5):
        base_codes = codes[:n]
        base = train[train["Codi"].isin(base_codes)]
        cand = train[~train["Codi"].isin(base_codes)]
        if base["class_id"].nunique() == len(CLASSES) and cand["Codi"].nunique() >= 20:
            return base.copy(), cand.copy()
    base_codes = codes[:n_base]
    return train[train["Codi"].isin(base_codes)].copy(), train[~train["Codi"].isin(base_codes)].copy()


def make_grid(df: pd.DataFrame, nx: int, nz: int) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    xs = np.linspace(df["UTM_X"].quantile(0.02), df["UTM_X"].quantile(0.98), nx)
    ys = np.linspace(df["UTM_Y"].quantile(0.02), df["UTM_Y"].quantile(0.98), nx)
    zs = np.linspace(df["Cota"].quantile(0.05), df["Cota"].quantile(0.95), nz)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="xy")
    return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]), (xs, ys, zs)


def candidate_scores(base: pd.DataFrame, candidates: pd.DataFrame, n_neighbors: int, anisotropy: float, seed: int, ensemble_size: int) -> pd.DataFrame:
    locs = candidates.groupby("Codi")[["UTM_X", "UTM_Y"]].first()
    zlo, zhi = np.percentile(base["Cota"], [10, 90])
    z = np.linspace(zlo, zhi, 24)
    tree = cKDTree(base.groupby("Codi")[["UTM_X", "UTM_Y"]].first().to_numpy())
    rows = []
    for code, row in locs.iterrows():
        pts = np.column_stack([np.full_like(z, row["UTM_X"], dtype=float), np.full_like(z, row["UTM_Y"], dtype=float), z])
        proba, _ = ensemble_predict(base, pts, n_neighbors, anisotropy, seed, ensemble_size)
        ent = entropy_normalized(proba)
        dist = np.full_like(ent, tree.query([[row["UTM_X"], row["UTM_Y"]]], k=1)[0][0], dtype=float)
        rows.append({"Codi": code, "UTM_X": row["UTM_X"], "UTM_Y": row["UTM_Y"], "entropy": float(ent.mean()), "distance": float(dist.mean())})
    scores = pd.DataFrame(rows)
    scores["distance_score"] = minmax(scores["distance"].to_numpy())
    scores["entropy_score"] = minmax(scores["entropy"].to_numpy())
    scores["evi"] = evi_score(scores["entropy"].to_numpy(), scores["distance"].to_numpy())
    return scores


def multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> float:
    onehot = np.eye(n_classes)[np.asarray(y_true, int)]
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


def ece_score(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    conf = proba.max(axis=1)
    pred = proba.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, n_bins, endpoint=False), np.linspace(0.1, 1, n_bins)):
        mask = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def reliability_data(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true).astype(float)
    rows = []
    for i, (lo, hi) in enumerate(zip(np.linspace(0, 1, n_bins, endpoint=False), np.linspace(0.1, 1, n_bins))):
        mask = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        rows.append({"bin": i, "confidence": float(conf[mask].mean()) if mask.any() else np.nan, "accuracy": float(correct[mask].mean()) if mask.any() else np.nan, "n": int(mask.sum())})
    return pd.DataFrame(rows)


def risk_coverage_data(y_true: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    conf = proba.max(axis=1)
    err = (proba.argmax(axis=1) != y_true).astype(float)
    order = np.argsort(-conf)
    rows = []
    for frac in np.linspace(0.1, 1.0, 10):
        n = max(1, int(frac * len(order)))
        rows.append({"coverage": frac, "risk": float(err[order[:n]].mean())})
    return pd.DataFrame(rows)


def metric_row(y_true: np.ndarray, proba: np.ndarray, prefix: dict) -> dict:
    pred = proba.argmax(axis=1)
    labels = list(range(len(CLASSES)))
    row = {
        **prefix,
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "log_loss": float(log_loss(y_true, np.clip(proba, 1e-9, 1.0), labels=labels)),
        "brier": multiclass_brier_score(y_true, proba, len(CLASSES)),
        "ece": ece_score(y_true, proba),
        "mean_entropy": float(entropy_normalized(proba).mean()),
        "low_conf_error": float((pred[proba.max(axis=1) <= np.quantile(proba.max(axis=1), 0.2)] != y_true[proba.max(axis=1) <= np.quantile(proba.max(axis=1), 0.2)]).mean()),
        "high_conf_error": float((pred[proba.max(axis=1) >= np.quantile(proba.max(axis=1), 0.8)] != y_true[proba.max(axis=1) >= np.quantile(proba.max(axis=1), 0.8)]).mean()),
    }
    report = classification_report(y_true, pred, labels=labels, target_names=CLASSES, output_dict=True, zero_division=0)
    for c in CLASSES:
        row[f"{c}_precision"] = float(report[c]["precision"])
        row[f"{c}_recall"] = float(report[c]["recall"])
        row[f"{c}_f1"] = float(report[c]["f1-score"])
    return row


def select_codes(scores: pd.DataFrame, strategy: str, budget: int, seed: int) -> list[str]:
    budget = min(budget, len(scores))
    if strategy == "random":
        return scores.sample(n=budget, random_state=seed)["Codi"].tolist()
    col = {"distance": "distance_score", "entropy": "entropy_score", "evi": "evi"}[strategy]
    return scores.sort_values(col, ascending=False).head(budget)["Codi"].tolist()


def run_experiments(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, dict]:
    out = cfg.output_dir
    metrics, reliability, risk, entropy_error, quintiles = [], [], [], [], []
    selected_maps = []
    grid_payload = {}
    for repeat in range(cfg.outer_repeats):
        train_outer, test = outer_split(df, repeat, cfg.seed)
        base, candidates = split_base_candidate(train_outer, cfg.seed + repeat * 17, cfg.base_fraction)
        n_neighbors, anisotropy = tune_hyperparameters(base, cfg.seed + repeat)
        x_test = test[["UTM_X", "UTM_Y", "Cota"]].to_numpy()
        y_test = test["class_id"].to_numpy()

        nn, c, s = fit_knn(base, 1, anisotropy)
        det, dc, ds = fit_knn(base, n_neighbors, anisotropy)
        for name, proba in [
            ("nearest_neighbor", predict_knn((nn, c, s, anisotropy), x_test)),
            ("deterministic_knn", predict_knn((det, dc, ds, anisotropy), x_test)),
        ]:
            metrics.append(metric_row(y_test, proba, {"repeat": repeat, "model": name, "strategy": "none", "budget": 0, "n_train_boreholes": base["Codi"].nunique()}))

        base_proba, disagreement = ensemble_predict(base, x_test, n_neighbors, anisotropy, cfg.seed + repeat, cfg.ensemble_size)
        metrics.append(metric_row(y_test, base_proba, {"repeat": repeat, "model": "ensemble_initial", "strategy": "none", "budget": 0, "n_train_boreholes": base["Codi"].nunique()}))
        reliability.append(reliability_data(y_test, base_proba).assign(repeat=repeat))
        risk.append(risk_coverage_data(y_test, base_proba).assign(repeat=repeat))
        ent = entropy_normalized(base_proba)
        err = (base_proba.argmax(axis=1) != y_test).astype(int)
        entropy_error.append(pd.DataFrame({"repeat": repeat, "entropy": ent, "error": err, "disagreement": disagreement}))
        quintiles.append(pd.DataFrame({"repeat": repeat, "quintile": pd.qcut(ent, 5, labels=False, duplicates="drop"), "error": err}).groupby(["repeat", "quintile"], as_index=False)["error"].mean())

        scores = candidate_scores(base, candidates, n_neighbors, anisotropy, cfg.seed + repeat, cfg.ensemble_size)
        for budget in cfg.budgets:
            for strategy in STRATEGIES:
                codes = select_codes(scores, strategy, budget, cfg.seed + 1000 * repeat + budget)
                selected = candidates[candidates["Codi"].isin(codes)]
                augmented = pd.concat([base, selected], ignore_index=True)
                proba, _ = ensemble_predict(augmented, x_test, n_neighbors, anisotropy, cfg.seed + repeat + budget, cfg.ensemble_size)
                metrics.append(metric_row(y_test, proba, {"repeat": repeat, "model": "ensemble_retrained", "strategy": strategy, "budget": budget, "n_train_boreholes": augmented["Codi"].nunique()}))
                if repeat == 0:
                    selected_maps.append(scores[scores["Codi"].isin(codes)].assign(strategy=strategy, budget=budget))

        if repeat == 0:
            grid, axes = make_grid(base, cfg.grid_xy, cfg.grid_z)
            gp, gv = ensemble_predict(base, grid, n_neighbors, anisotropy, cfg.seed, cfg.ensemble_size)
            tree = cKDTree(base.groupby("Codi")[["UTM_X", "UTM_Y"]].first().to_numpy())
            dist = tree.query(grid[:, :2], k=1)[0]
            entropy = entropy_normalized(gp)
            grid_payload = {"grid": grid, "axes": axes, "proba": gp, "entropy": entropy, "distance": dist, "evi": evi_score(entropy, dist), "variance": gv, "base": base, "test": test, "scores": scores, "selected": pd.concat(selected_maps) if selected_maps else pd.DataFrame()}

    m = pd.DataFrame(metrics)
    initial = m[m["model"] == "ensemble_initial"][["repeat", "macro_f1", "log_loss", "brier"]].rename(columns={"macro_f1": "initial_macro_f1", "log_loss": "initial_log_loss", "brier": "initial_brier"})
    m = m.merge(initial, on="repeat", how="left")
    m["absolute_macro_f1_improvement"] = m["macro_f1"] - m["initial_macro_f1"]
    m["relative_macro_f1_improvement"] = m["absolute_macro_f1_improvement"] / m["initial_macro_f1"].replace(0, np.nan)
    m["absolute_log_loss_reduction"] = m["initial_log_loss"] - m["log_loss"]
    m["absolute_brier_reduction"] = m["initial_brier"] - m["brier"]
    (out / "metrics").mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "metrics" / "metrics_long.csv", index=False)
    pd.concat(reliability).to_csv(out / "metrics" / "reliability.csv", index=False)
    pd.concat(risk).to_csv(out / "metrics" / "risk_coverage.csv", index=False)
    pd.concat(entropy_error).to_csv(out / "metrics" / "entropy_error.csv", index=False)
    pd.concat(quintiles).to_csv(out / "metrics" / "uncertainty_quintiles.csv", index=False)
    summarize_virtual_drilling(m, out)
    return m, grid_payload


def summarize_virtual_drilling(metrics: pd.DataFrame, out: Path) -> None:
    rows = []
    retr = metrics[metrics["model"] == "ensemble_retrained"]
    for (budget, strategy), g in retr.groupby(["budget", "strategy"]):
        vals = g["absolute_macro_f1_improvement"].dropna().to_numpy()
        ref = retr[(retr["budget"] == budget) & (retr["strategy"] == "random")].sort_values("repeat")["absolute_macro_f1_improvement"].to_numpy()
        cur = g.sort_values("repeat")["absolute_macro_f1_improvement"].to_numpy()
        diff = cur - ref if len(cur) == len(ref) else np.array([])
        p = float(wilcoxon(diff).pvalue) if len(diff) > 1 and np.any(diff != 0) else np.nan
        rows.append({
            "budget": budget,
            "strategy": strategy,
            "mean_absolute_macro_f1_improvement": float(np.mean(vals)),
            "ci95_low": float(np.mean(vals) - 1.96 * np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else np.nan,
            "ci95_high": float(np.mean(vals) + 1.96 * np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else np.nan,
            "paired_wilcoxon_p_vs_random": p,
        })
    pd.DataFrame(rows).to_csv(out / "metrics" / "virtual_drilling_summary.csv", index=False)


def save_fig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_outputs(df: pd.DataFrame, metrics: pd.DataFrame, payload: dict, out: Path) -> None:
    figdir = out / "figures"
    bh = df.groupby("Codi")[["UTM_X", "UTM_Y"]].first()
    plt.figure(figsize=(7, 6)); plt.scatter(bh["UTM_X"], bh["UTM_Y"], s=8, c="#2f4858"); plt.xlabel("UTM X"); plt.ylabel("UTM Y"); plt.title("Study area and borehole distribution"); save_fig(figdir / "01_study_area_boreholes.png")
    plt.figure(figsize=(7, 6)); plt.hist2d(bh["UTM_X"], bh["UTM_Y"], bins=35, cmap="viridis"); plt.colorbar(label="Borehole count"); plt.xlabel("UTM X"); plt.ylabel("UTM Y"); plt.title("Borehole-density map"); save_fig(figdir / "02_borehole_density.png")
    counts = df["lithology"].value_counts().reindex(CLASSES); plt.figure(figsize=(6, 4)); plt.bar(counts.index, counts.values, color=[CLASS_COLORS[c] for c in CLASSES]); plt.ylabel("Records"); plt.title("Lithological class distribution"); save_fig(figdir / "03_lithology_distribution.png")
    draw_workflow(figdir / "04_workflow_diagram.png")
    plot_3d_boreholes(df, figdir / "05_3d_borehole_logs.png")
    plot_grid_static(payload, figdir)
    plot_reliability(out / "metrics" / "reliability.csv", figdir / "12_reliability_diagram.png")
    plot_risk(out / "metrics" / "risk_coverage.csv", figdir / "13_risk_coverage_curve.png")
    plot_virtual(metrics, figdir / "14_virtual_drilling_comparison.png")
    plot_selected(payload, figdir / "15_selected_candidate_boreholes.png")
    write_html(payload, out)


def draw_workflow(path: Path) -> None:
    labels = ["Download real data", "Clean and manifest", "Spatial holdout", "Base/candidate split", "KNN ensemble", "EVI scoring", "Virtual drilling", "Evaluate metrics"]
    plt.figure(figsize=(11, 2.4)); ax = plt.gca(); ax.axis("off")
    for i, lab in enumerate(labels):
        ax.text(i, 0.5, lab, ha="center", va="center", bbox=dict(boxstyle="round,pad=0.35", fc="#f2f2f2", ec="#555"))
        if i < len(labels) - 1:
            ax.annotate("", xy=(i + 0.42, 0.5), xytext=(i + 0.58, 0.5), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-0.7, len(labels) - 0.3); ax.set_ylim(0, 1); save_fig(path)


def plot_3d_boreholes(df: pd.DataFrame, path: Path) -> None:
    sample = df.groupby("Codi", group_keys=False).apply(lambda g: g.sample(min(len(g), 25), random_state=1)).sample(min(3500, len(df)), random_state=1)
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    for c in CLASSES:
        s = sample[sample["lithology"] == c]
        ax.scatter(s["UTM_X"], s["UTM_Y"], s["Cota"], s=3, color=CLASS_COLORS[c], label=c)
    ax.set_xlabel("UTM X"); ax.set_ylabel("UTM Y"); ax.set_zlabel("Cota"); ax.set_title("3D borehole log visualization"); ax.legend(markerscale=4); save_fig(path)


def payload_volume(payload: dict, values: np.ndarray) -> np.ndarray:
    xs, ys, zs = payload["axes"]
    return values.reshape(len(ys), len(xs), len(zs))


def plot_grid_static(payload: dict, figdir: Path) -> None:
    grid = payload["grid"]; pred = payload["proba"].argmax(axis=1); conf = payload["proba"].max(axis=1)
    sample = np.linspace(0, len(grid) - 1, min(6000, len(grid))).astype(int)
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    ax.scatter(grid[sample, 0], grid[sample, 1], grid[sample, 2], c=[CLASS_COLORS[CLASSES[i]] for i in pred[sample]], s=4, alpha=0.45)
    ax.set_title("3D voxel lithology model"); ax.set_xlabel("UTM X"); ax.set_ylabel("UTM Y"); ax.set_zlabel("Cota"); save_fig(figdir / "06_3d_voxel_lithology_model.png")
    plot_cross_sections(payload, pred, "Most probable lithology", figdir / "07_orthogonal_lithology_cross_sections.png", categorical=True)
    plot_cross_sections(payload, payload["entropy"], "Predictive entropy", figdir / "08_predictive_entropy_cross_sections.png")
    plot_cross_sections(payload, payload["distance"], "Nearest-borehole distance", figdir / "09_nearest_borehole_distance_cross_sections.png")
    plot_cross_sections(payload, payload["evi"], "Evidence-Aware Virtual Drilling Index", figdir / "10_evi_cross_sections.png")
    mask = conf >= np.quantile(conf, 0.65)
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(111, projection="3d")
    idx = sample[mask[sample]]
    ax.scatter(grid[idx, 0], grid[idx, 1], grid[idx, 2], c=[CLASS_COLORS[CLASSES[i]] for i in pred[idx]], s=5, alpha=0.65)
    ax.set_title("Confidence-masked 3D lithology model"); ax.set_xlabel("UTM X"); ax.set_ylabel("UTM Y"); ax.set_zlabel("Cota"); save_fig(figdir / "11_confidence_masked_3d_lithology_model.png")


def plot_cross_sections(payload: dict, values: np.ndarray, title: str, path: Path, categorical: bool = False) -> None:
    xs, ys, zs = payload["axes"]; vol = payload_volume(payload, values)
    ix, iy, iz = len(xs) // 2, len(ys) // 2, len(zs) // 2
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    cmap = matplotlib.colors.ListedColormap([CLASS_COLORS[c] for c in CLASSES]) if categorical else "magma"
    for ax, img, extent, lab in [
        (axes[0], vol[:, :, iz], [xs.min(), xs.max(), ys.min(), ys.max()], "XY"),
        (axes[1], vol[:, ix, :].T, [ys.min(), ys.max(), zs.min(), zs.max()], "YZ"),
        (axes[2], vol[iy, :, :].T, [xs.min(), xs.max(), zs.min(), zs.max()], "XZ"),
    ]:
        im = ax.imshow(img, origin="lower", aspect="auto", extent=extent, cmap=cmap)
        ax.set_title(lab)
    fig.suptitle(title)
    if not categorical:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    save_fig(path)


def plot_reliability(csv: Path, path: Path) -> None:
    rel = pd.read_csv(csv).groupby("bin", as_index=False)[["confidence", "accuracy"]].mean()
    plt.figure(figsize=(5, 5)); plt.plot([0, 1], [0, 1], "--", color="gray"); plt.plot(rel["confidence"], rel["accuracy"], marker="o", color="#2f4858"); plt.xlabel("Mean confidence"); plt.ylabel("Observed accuracy"); plt.title("Reliability diagram"); save_fig(path)


def plot_risk(csv: Path, path: Path) -> None:
    r = pd.read_csv(csv).groupby("coverage", as_index=False)["risk"].mean()
    plt.figure(figsize=(6, 4)); plt.plot(r["coverage"], r["risk"], marker="o", color="#33658a"); plt.xlabel("Coverage"); plt.ylabel("Error risk"); plt.title("Risk-coverage curve"); save_fig(path)


def plot_virtual(metrics: pd.DataFrame, path: Path) -> None:
    s = metrics[metrics["model"] == "ensemble_retrained"].groupby(["budget", "strategy"], as_index=False)["absolute_macro_f1_improvement"].mean()
    piv = s.pivot(index="budget", columns="strategy", values="absolute_macro_f1_improvement").reindex(columns=STRATEGIES)
    piv.plot(kind="bar", figsize=(8, 4), color=["#8d99ae", "#5ab4ac", "#d8b365", "#7b6d8d"])
    plt.ylabel("Macro F1 improvement vs initial ensemble"); plt.title("Virtual drilling comparison"); save_fig(path)


def plot_selected(payload: dict, path: Path) -> None:
    scores = payload["scores"]; selected = payload.get("selected", pd.DataFrame())
    plt.figure(figsize=(7, 6)); plt.scatter(scores["UTM_X"], scores["UTM_Y"], s=8, c="#c9c9c9", label="candidate")
    for st, color in zip(STRATEGIES, ["#666", "#5ab4ac", "#d8b365", "#7b6d8d"]):
        sub = selected[(selected["strategy"] == st) & (selected["budget"] == selected["budget"].max())] if not selected.empty else pd.DataFrame()
        if len(sub):
            plt.scatter(sub["UTM_X"], sub["UTM_Y"], s=35, label=st, color=color)
    plt.xlabel("UTM X"); plt.ylabel("UTM Y"); plt.title("Selected candidate boreholes"); plt.legend(); save_fig(path)


def write_html(payload: dict, out: Path) -> None:
    inter = out / "interactive"; inter.mkdir(parents=True, exist_ok=True)
    grid = payload["grid"]; pred = payload["proba"].argmax(axis=1); ent = payload["entropy"]; evi = payload["evi"]
    sample = np.linspace(0, len(grid) - 1, min(8000, len(grid))).astype(int)
    def html_scatter(title, color_values, colorscale="Viridis"):
        return f"""<!doctype html><html><head><meta charset='utf-8'><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><title>{title}</title></head><body><div id='plot' style='width:100%;height:95vh'></div><script>
const trace={{type:'scatter3d',mode:'markers',x:{grid[sample,0].round(2).tolist()},y:{grid[sample,1].round(2).tolist()},z:{grid[sample,2].round(2).tolist()},marker:{{size:2,color:{np.asarray(color_values)[sample].round(4).tolist()},colorscale:'{colorscale}',opacity:0.65}}}};
Plotly.newPlot('plot',[trace],{{title:'{title}',scene:{{xaxis:{{title:'UTM X'}},yaxis:{{title:'UTM Y'}},zaxis:{{title:'Cota'}}}}}});
</script></body></html>"""
    (inter / "3d_lithology_model.html").write_text(html_scatter("3D lithology model", pred, "Portland"), encoding="utf-8")
    (inter / "uncertainty_explorer.html").write_text(html_scatter("Predictive entropy explorer", ent, "Magma"), encoding="utf-8")
    scores = payload["scores"]
    html = f"""<!doctype html><html><head><meta charset='utf-8'><script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script><title>Virtual drilling candidates</title></head><body><div id='plot' style='width:100%;height:95vh'></div><script>
const trace={{type:'scatter',mode:'markers',x:{scores['UTM_X'].round(2).tolist()},y:{scores['UTM_Y'].round(2).tolist()},text:{scores['Codi'].astype(str).tolist()},marker:{{size:7,color:{scores['evi'].round(4).tolist()},colorscale:'Magma',colorbar:{{title:'EVI'}}}}}};
Plotly.newPlot('plot',[trace],{{title:'Virtual drilling candidate EVI map',xaxis:{{title:'UTM X'}},yaxis:{{title:'UTM Y',scaleanchor:'x'}}}});
</script></body></html>"""
    (inter / "virtual_drilling_candidates.html").write_text(html, encoding="utf-8")


def parse_args() -> Config:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outer-repeats", type=int, default=3)
    p.add_argument("--ensemble-size", type=int, default=5)
    p.add_argument("--grid-xy", type=int, default=28)
    p.add_argument("--grid-z", type=int, default=18)
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    a = p.parse_args()
    return Config(seed=a.seed, outer_repeats=a.outer_repeats, ensemble_size=a.ensemble_size, grid_xy=a.grid_xy, grid_z=a.grid_z, output_dir=a.output_dir)


def main() -> None:
    cfg = parse_args()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    path, _ = download_data(cfg.output_dir)
    df = load_clean_data(path, cfg.output_dir)
    metrics, payload = run_experiments(df, cfg)
    plot_outputs(df, metrics, payload, cfg.output_dir)
    print(f"Completed workflow. Outputs written to {cfg.output_dir.resolve()}")


if __name__ == "__main__":
    main()
