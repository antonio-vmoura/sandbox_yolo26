"""Shared helpers of the paper notebooks (``reproducibility/visapp2027/notebooks/`` of sandbox_yolo26).

Everything here is read-only with respect to the three model repositories: it only reads the pipeline
outputs under ``<repo>/logs/<pipeline>/`` and writes into ``reproducibility/visapp2027/exports/``. Every loader
returns ``None`` (or an empty frame) for a file that does not exist yet, so the notebooks can be run at any
stage of the experiments and simply show more when re-run later.

Dependencies: numpy, pandas, matplotlib (scipy optional — exact fallbacks are implemented here).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent                                   # reproducibility/visapp2027/
PROJECTS = Path(os.environ.get("PAPER_PROJECTS_ROOT", WORKSPACE.parents[2]))   # folder holding the repositories
EXPORTS = Path(os.environ.get("PAPER_EXPORTS_DIR", WORKSPACE / "exports"))   # override only for tests
CSV_DIR, TEX_DIR, FIG_DIR = EXPORTS / "tables_csv", EXPORTS / "tables_latex", EXPORTS / "figures"

#: The study's run of every architecture: ``<repo>/logs/pipeline_final_v1/`` (U-Net trained 2026-10-02, SAM 3
#: 2026-10-02 → 10-13, YOLO26 2026-10-02 → 10-17; Phase 5 efficiency of all three re-measured on an idle GPU on
#: 2026-10-17). A U-Net re-run with a wider Phase 3 search was planned on 2026-10-13 and not executed.
PIPELINE = os.environ.get("PAPER_PIPELINE", "pipeline_final_v1")

REPOS = {"unet": "sandbox_unet", "sam3": "sandbox_sam3", "yolo26": "sandbox_yolo26"}
ARCH_LABEL = {"unet": "U-Net", "sam3": "SAM 3", "yolo26": "YOLO26-seg"}
ARCH_COLOR = {"yolo26": "#2a78d6", "unet": "#eb6834", "sam3": "#1baf7a"}   # same slots as the repositories
VARIANT_COLOR = {"baseline": "#8a8985", "optimized": "#0b0b0b"}
YOLO_SIZES = ["nano", "small", "medium", "large", "xlarge"]
YOLO_SHORT = {"nano": "n", "small": "s", "medium": "m", "large": "l", "xlarge": "x"}

#: Display names of every system, in table order.
SYSTEMS: list[tuple[str, str, str]] = (
    [("unet", "unet", "U-Net"), ("sam3", "sam3", "SAM 3")]
    + [("yolo26", m, f"YOLO26-{YOLO_SHORT[m]}") for m in YOLO_SIZES]
)

#: Budget per phase (epochs; patience = epochs, no early stopping).
BUDGET = {"unet": {"phase1": 120, "phase2": 120, "phase3": 30, "phase4": 120},
          "yolo26": {"phase1": 120, "phase2": 120, "phase3": 30, "phase4": 120},
          "sam3": {"phase1": 30, "phase2": 30, "phase3": 10, "phase4": 30}}
HPO_TRIALS = {"unet": 30, "yolo26": 30, "sam3": 10}

PIXEL_KEYS = ["jsi", "dsc", "jsi_thr", "biou", "nsd", "hd95", "sensitivity", "specificity"]
METRIC_LABEL = {"jsi": "JSI", "dsc": "DSC", "jsi_thr": "JSI$_{0.65}$", "biou": "BIoU", "nsd": "NSD",
                "hd95": "HD95 (px)", "sensitivity": "Sensitivity", "specificity": "Specificity"}
LOWER_IS_BETTER = {"hd95"}


def pipe_dir(arch: str, pipeline: str = PIPELINE) -> Path:
    """``<projects>/<repo>/logs/<pipeline>``."""
    return PROJECTS / REPOS[arch] / "logs" / pipeline


# ---------------------------------------------------------------------------
# Status banners
# ---------------------------------------------------------------------------
def banner(kind: str, message: str) -> None:
    """Print a one-line status banner: AVAILABLE, PENDING, IN PROGRESS, WARNING or NOTE."""
    icon = {"AVAILABLE": "✅", "PENDING": "⏳", "IN PROGRESS": "🔄", "WARNING": "⚠️", "NOTE": "ℹ️"}.get(kind, "•")
    print(f"{icon} [{kind}: {message}]")


# ---------------------------------------------------------------------------
# Safe readers
# ---------------------------------------------------------------------------
def read_json(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def read_csv(path: Path, **kw) -> pd.DataFrame | None:
    """CSV or ``None`` when missing/empty/torn (a live run may be mid-write)."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p, on_bad_lines="skip", **kw)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, UnicodeDecodeError):
        return None
    return df if len(df) else None


def read_results(path: Path) -> pd.DataFrame | None:
    """Per-epoch ``results.csv``: numeric, one row per epoch (last record wins), cumulative ``hours``."""
    df = read_csv(path)
    if df is None:
        return None
    df.columns = [c.strip() for c in df.columns]
    if "epoch" not in df:
        return None
    for c in df.columns:
        if c != "improved":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[df["epoch"].notna()].astype({"epoch": int})
    df = df.drop_duplicates("epoch", keep="last").sort_values("epoch").reset_index(drop=True)
    if "metrics/mAP50-95(M)" in df:                                   # Ultralytics
        df["fitness"] = df["metrics/mAP50-95(B)"] + df["metrics/mAP50-95(M)"]
        df["hours"] = df["time"] / 3600
    elif "time_s" in df:
        df["hours"] = df["time_s"].cumsum() / 3600
    return df


def run_state(run_dir: Path) -> dict:
    return read_json(Path(run_dir) / "run_state.json") or {}


def best_epoch(df: pd.DataFrame, criterion: str, ties: str = "earliest") -> int | None:
    """Epoch selected as ``best.pt``: max of ``criterion``; ties → earliest (U-Net, SAM 3) or latest (Ultralytics)."""
    if df is None or criterion not in df or df[criterion].notna().sum() == 0:
        return None
    s = df[criterion]
    hits = df.index[s == s.max()]
    return int(df.loc[hits[-1] if ties == "latest" else hits[0], "epoch"])


# ---------------------------------------------------------------------------
# Statistics (scipy when available, exact/standard fallbacks otherwise)
# ---------------------------------------------------------------------------
def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Seeded percentile bootstrap 95 % CI of the mean — the exact routine of the pipelines'
    ``segmentation_metrics.bootstrap_ci`` (fresh ``default_rng(seed)``, one (n_boot × n) draw)."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return math.nan, math.nan
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def wilcoxon_p(d: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p (zero differences discarded; normal approximation with tie correction)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) < 10:
        return math.nan
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(d, zero_method="wilcox").pvalue)
    except ImportError:
        r = pd.Series(np.abs(d)).rank().to_numpy()
        w = r[d > 0].sum()
        n = len(d)
        mu = n * (n + 1) / 4
        _, counts = np.unique(np.abs(d), return_counts=True)
        var = n * (n + 1) * (2 * n + 1) / 24 - (counts ** 3 - counts).sum() / 48
        z = (w - mu) / math.sqrt(var)
        return float(math.erfc(abs(z) / math.sqrt(2)))


def holm(p: Iterable[float]) -> np.ndarray:
    """Holm–Bonferroni adjusted p-values (NaN kept)."""
    p = np.asarray(list(p), float)
    out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for i, j in enumerate(order):
        running = max(running, (m - i) * p[j])
        out[j] = min(1.0, running)
    return out


def paired_summary(a: pd.Series, b: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Paired comparison of per-image scores (index = image ID): mean difference b − a, CI, Wilcoxon, wins."""
    j = a.index.intersection(b.index)
    d = (b.loc[j] - a.loc[j]).to_numpy(float)
    d = d[np.isfinite(d)]
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return {"n": len(d), "mean_a": float(a.loc[j].mean()), "mean_b": float(b.loc[j].mean()),
            "delta": float(d.mean()) if len(d) else math.nan, "ci_low": lo, "ci_high": hi,
            "median_delta": float(np.median(d)) if len(d) else math.nan,
            "wilcoxon_p": wilcoxon_p(d), "n_b_higher": int((d > 0).sum()), "n_b_lower": int((d < 0).sum())}


# ---------------------------------------------------------------------------
# Formatting and export
# ---------------------------------------------------------------------------
def fmt(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:.{digits}f}"


def fmt_ci(mean: float, lo: float, hi: float, digits: int = 3) -> str:
    if mean is None or not math.isfinite(mean):
        return "—"
    return f"{mean:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def fmt_sd(mean: float, sd: float, digits: int = 3) -> str:
    if mean is None or not math.isfinite(mean):
        return "—"
    return f"{mean:.{digits}f} ± {sd:.{digits}f}"


def fmt_p(p: float) -> str:
    if p is None or not math.isfinite(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _tex(s: Any) -> str:
    s = str(s)
    if "$" in s:                      # already LaTeX math (e.g. JSI$_{0.65}$)
        return s
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                 ("±", r"$\pm$"), ("—", "--"), ("−", "$-$"), ("–", "--"), ("Δ", r"$\Delta$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"),
                 ("<", r"$<$"), (">", r"$>$")):
        s = s.replace(a, b)
    return s


def to_latex(df: pd.DataFrame, caption: str, label: str, index: bool = False) -> str:
    """``booktabs`` table (needs ``\\usepackage{booktabs}``); every cell is written as displayed."""
    d = df.reset_index() if index else df
    cols = list(d.columns)
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{_tex(caption)}}}", rf"\label{{{label}}}",
             r"\begin{tabular}{" + "l" * 1 + "c" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(rf"\textbf{{{_tex(c)}}}" for c in cols) + r" \\", r"\midrule"]
    for _, row in d.iterrows():
        lines.append(" & ".join(_tex(v) for v in row.tolist()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


EXPORTED: list[str] = []


def export_table(df: pd.DataFrame, name: str, caption: str, index: bool = False) -> None:
    """Write ``exports/tables_csv/<name>.csv`` and ``exports/tables_latex/<name>.tex``."""
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_DIR / f"{name}.csv", index=index)
    (TEX_DIR / f"{name}.tex").write_text(to_latex(df, caption, f"tab:{name}", index=index))
    EXPORTED.append(f"tables: {name}.csv / .tex")


def setup_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.labelcolor": "#52514e", "axes.edgecolor": "#52514e", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e4e3df", "grid.linewidth": 0.8,
        "xtick.color": "#52514e", "ytick.color": "#52514e", "text.color": "#0b0b0b",
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save_fig(fig, name: str) -> None:
    """Write ``exports/figures/<name>.pdf`` (vector, for LaTeX) and ``.png`` (300 dpi)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    EXPORTED.append(f"figure: {name}.pdf / .png")


def list_exports(prefix: str) -> None:
    print(f"Exports written by this notebook (prefix '{prefix}'):")
    for e in EXPORTED:
        print("  ", e)
    if not EXPORTED:
        print("   (none)")


# ---------------------------------------------------------------------------
# Pipeline loaders (all graceful)
# ---------------------------------------------------------------------------
def summary(arch: str, name: str, pipeline: str = PIPELINE) -> pd.DataFrame | None:
    return read_csv(pipe_dir(arch, pipeline) / "summary" / f"{name}.csv")


def final_report(arch: str, pipeline: str = PIPELINE) -> dict | None:
    return read_json(pipe_dir(arch, pipeline) / "summary" / "final_results.json")


def run_dirs(arch: str, model: str, pipeline: str = PIPELINE) -> dict[str, Path]:
    """Phase 1 / 4 run folders, CV folder and HPO folder of one model."""
    root = pipe_dir(arch, pipeline)
    if arch == "yolo26":
        return {"phase1": root / "phase1_baseline" / f"yolo26_{model}_baseline",
                "phase4": root / "phase4_optimized" / f"yolo26_{model}_optimized",
                "cv": root / "phase2_cv_baseline" / f"yolo26_{model}", "tune": root / "phase3_hpo" / f"tune_{model}"}
    return {"phase1": root / "phase1_baseline" / f"{model}_baseline",
            "phase4": root / "phase4_optimized" / f"{model}_optimized",
            "cv": root / "phase2_cv_baseline" / model, "tune": root / "phase3_hpo" / f"tune_{model}"}


def cv_folds(arch: str, model: str, pipeline: str = PIPELINE) -> dict[int, pd.DataFrame]:
    d = run_dirs(arch, model, pipeline)["cv"] / "runs"
    out = {}
    for f in sorted(d.glob("fold_*/results.csv")) if d.is_dir() else []:
        df = read_results(f)
        if df is not None:
            out[int(f.parent.name.split("_")[1])] = df
    return out


def cv_pixel_folds(arch: str, model: str, pipeline: str = PIPELINE) -> pd.DataFrame | None:
    """Fold-wise pixel metrics of each fold's best.pt on its held-out fold (test rule, full resolution)."""
    return read_csv(run_dirs(arch, model, pipeline)["cv"] / "pixel_metrics_per_fold.csv")


def per_image(arch: str, model: str, variant: str, precision: str = "fp32",
              pipeline: str = PIPELINE) -> pd.DataFrame | None:
    """Phase 5 per-image test scores indexed by ISIC ID."""
    df = read_csv(pipe_dir(arch, pipeline) / "phase5_test" / "per_image" / f"{variant}_{model}_{precision}.csv")
    if df is None:
        return None
    df.index = [Path(str(p)).stem.split("_jpg")[0] for p in df["image"]]
    df["lesion_frac"] = df["gt_px"] / (df["height"] * df["width"])
    return df


def phase_status(arch: str, model: str, pipeline: str = PIPELINE) -> dict[str, str]:
    """Human-readable status of every phase of one model."""
    d = run_dirs(arch, model, pipeline)
    root = pipe_dir(arch, pipeline)
    st: dict[str, str] = {}
    for ph in ("phase1", "phase4"):
        s = run_state(d[ph]).get("status")
        r = read_results(d[ph] / "results.csv")
        st[ph] = ("complete" if s == "complete" else f"running (epoch {int(r.epoch.max())})" if r is not None
                  else "not started")
    folds = {k: run_state(d["cv"] / "runs" / f"fold_{k}").get("status") for k in range(5)}
    n_done = sum(v == "complete" for v in folds.values())
    st["phase2"] = "complete" if n_done == 5 else (f"{n_done}/5 folds" if any(folds.values()) else "not started")
    h = read_json(d["tune"] / "hpo_state.json") or {}
    t = read_csv(d["tune"] / "tune_results.csv")
    n_t = 0 if t is None else len(t)
    st["phase3"] = ("complete" if h.get("status") == "complete"
                    else f"{n_t}/{HPO_TRIALS[arch]} trials" if h or n_t else "not started")
    acc = read_json(root / "phase5_test" / "accuracy" / f"optimized_{model}_fp32.json")
    st["phase5"] = "complete" if acc and (root / "summary" / "test_accuracy.csv").exists() else "not started"
    return st


# ---------------------------------------------------------------------------
# Search spaces (Phase 3), as defined in each repository (for the "winner at a bound" analysis)
# ---------------------------------------------------------------------------
#: name -> (low, high, log-scale)
SEARCH_SPACE: dict[str, dict[str, tuple[float, float, bool]]] = {
    "unet": {"lr0": (1e-4, 1e-2, True), "weight_decay": (1e-6, 1e-3, True), "beta1": (0.80, 0.95, False),
             "dropout": (0.10, 0.40, False), "degrees": (0.0, 45.0, False), "translate": (0.0, 0.20, False),
             "scale": (0.0, 0.30, False), "fliplr": (0.0, 0.5, False), "flipud": (0.0, 0.5, False)},
    "sam3": {"lr_scale": (0.01, 0.2, True), "weight_decay": (0.01, 0.2, True), "lrd_vision_backbone": (0.6, 1.0, False),
             "scheduler_warmup": (1, 1000, True), "hflip_p": (0.0, 0.5, False), "resize_min_size": (320, 1008, False)},
    "yolo26": {"lr0": (1e-3, 4e-3, False), "lrf": (0.005, 0.05, False), "momentum": (0.85, 0.95, False),
               "weight_decay": (1e-6, 1e-4, False), "warmup_epochs": (1, 5, False), "cls": (0.2, 1.5, False),
               "dfl": (0.8, 1.5, False), "hsv_h": (0.005, 0.025, False), "hsv_s": (0.3, 0.9, False),
               "hsv_v": (0.2, 0.7, False), "translate": (0.05, 0.20, False), "flipud": (0.0, 0.10, False),
               "mosaic": (0.7, 1.0, False), "mixup": (0.0, 0.05, False), "copy_paste": (0.0, 0.05, False)},
}
FITNESS_LABEL = {"unet": "best val JSI (256 px, 100 images)", "sam3": "best val JSI (100 images)",
                 "yolo26": "box + mask mAP50-95 (val, 100 images)"}


#: Categorical hyperparameters (not placed on a 0–1 range): none in the study's search spaces.
CATEGORICAL_HPS: dict[str, dict[str, tuple[str, ...]]] = {}


def space_in(arch: str, table: pd.DataFrame) -> dict[str, tuple[float, float, bool]]:
    """The numeric search space of ``arch`` restricted to the columns of a ``tune_results.csv``."""
    return {k: v for k, v in SEARCH_SPACE[arch].items() if k in table.columns}


def bound_position(arch: str, name: str, value: float) -> float:
    """Position of ``value`` in its search range (0 = lower, 1 = upper bound; log scale where applicable)."""
    lo, hi, log = SEARCH_SPACE[arch][name]
    if log:
        lo, hi, value = math.log10(lo), math.log10(hi), math.log10(max(value, 1e-12))
    return (value - lo) / (hi - lo) if hi > lo else math.nan


def hpo_val_summary(arch: str, model: str, pipeline: str = PIPELINE) -> dict[str, Any] | None:
    """Phase 3 on the validation split: default (trial 0) vs best trial, trial SD, winner within 5 % of a bound."""
    t = read_csv(run_dirs(arch, model, pipeline)["tune"] / "tune_results.csv")
    if t is None:
        return None
    b = t.loc[t.fitness.idxmax()]
    at = [k for k in space_in(arch, t) if not (0.05 < bound_position(arch, k, float(b[k])) < 0.95)]
    sd = float(t.fitness.std(ddof=1)) if len(t) > 1 else math.nan
    return {"n_trials": len(t), "target": HPO_TRIALS[arch], "default": float(t.fitness.iloc[0]),
            "best": float(t.fitness.max()), "best_trial": int(t.fitness.idxmax()),
            "delta": float(t.fitness.max() - t.fitness.iloc[0]), "trial_sd": sd,
            "delta_over_sd": float((t.fitness.max() - t.fitness.iloc[0]) / sd) if sd and sd > 0 else math.nan,
            "at_bound": at, "table": t}


def cv_pixel_summary(arch: str, model: str, pipeline: str = PIPELINE) -> dict[str, tuple[float, float]] | None:
    """Mean ± sample SD (ddof = 1) over the folds of the full-resolution CV pixel metrics."""
    f = cv_pixel_folds(arch, model, pipeline)
    if f is None:
        return None
    out = {k: (float(f[k].mean()), float(f[k].std(ddof=1))) for k in PIXEL_KEYS if k in f}
    out["n_folds"] = (len(f), 0.0)
    out["n_empty_pred"] = (int(f["n_empty_pred"].sum()) if "n_empty_pred" in f else 0, 0.0)
    return out


def test_summary(arch: str, model: str, pipeline: str = PIPELINE) -> pd.DataFrame | None:
    """Rows of ``summary/test_accuracy.csv`` of one model (variant × precision) or ``None`` if Phase 5 is pending."""
    a = summary(arch, "test_accuracy", pipeline)
    if a is None or "model" not in a:
        return None
    a = a[a.model == model]
    return a if len(a) else None


def efficiency_summary(arch: str, pipeline: str = PIPELINE) -> pd.DataFrame | None:
    return summary(arch, "efficiency", pipeline)


def contended_runs(arch: str, pipeline: str = PIPELINE) -> list[str]:
    e = efficiency_summary(arch, pipeline)
    if e is None or "contended" not in e:
        return []
    return [f"{r.variant}/{r.model}/{r.precision}" for r in e.itertuples() if bool(r.contended)]


def hpo_gain_test(arch: str, model: str, pipeline: str = PIPELINE) -> pd.DataFrame | None:
    """Paired Optimized − Baseline test differences as computed by the pipeline (``summary/hpo_gain.csv``):
    one row per metric with baseline, optimized, delta, CI, Wilcoxon p, improved, worse."""
    g = summary(arch, "hpo_gain", pipeline)
    if g is None or "model" not in g or not (g.model == model).any():
        return None
    r = g[g.model == model].iloc[0]
    rows = []
    for k in ("jsi", "dsc", "biou", "nsd", "hd95"):
        if f"delta_{k}" not in r:
            continue
        rows.append({"metric": k, "baseline": r[f"{k}_baseline"], "optimized": r[f"{k}_optimized"],
                     "delta": r[f"delta_{k}"], "ci_low": r[f"delta_{k}_ci95_low"], "ci_high": r[f"delta_{k}_ci95_high"],
                     "wilcoxon_p": r[f"wilcoxon_p_{k}"], "improved": int(r[f"n_improved_{k}"]),
                     "worse": int(r[f"n_worse_{k}"])})
    return pd.DataFrame(rows)
