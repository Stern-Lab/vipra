#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import argparse
import csv

import numpy as np
import pandas as pd
from scipy import stats


RELEASE_ROOT = Path(__file__).resolve().parents[2]
AP_ANALYSIS_DIR = RELEASE_ROOT / "data_release/function_level_analysis"
GEOMETRY_ROOT = RELEASE_ROOT / "data_release/function_level_analysis/esm2_pca90_compactness"
DIVERSITY_ROOT = RELEASE_ROOT / "external/hhsearch_all_vs_all"
CATEGORY_FILE = RELEASE_ROOT / "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both.tsv"
LABEL_ALLOWLIST = "go_terms_above_0.5_percent_in_both"
OUT_DIR = RELEASE_ROOT / "outputs/function_level_analysis"


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def load_label_categories() -> dict[str, str]:
    with CATEGORY_FILE.open() as f:
        return {row["go_term"]: row["category"] for row in csv.DictReader(f, delimiter="\t")}


def load_ap_table(dataset: str) -> pd.DataFrame:
    df = read_tsv(AP_ANALYSIS_DIR / "per_label_by_run.tsv")
    df = df.loc[
        df["dataset"].eq(dataset) & df["label_allowlist_tag"].eq(LABEL_ALLOWLIST)
    ].copy()
    grouped = (
        df.groupby("label", as_index=False)
        .agg(
            category=("category", "first"),
            ap_mean=("ap_mean", "mean"),
            support=("total_support", "mean"),
        )
        .rename(columns={"label": "go_term"})
    )
    return grouped


def load_geometry_table(
    geometry_root: Path,
    dataset: str,
    category_map: dict[str, str],
) -> pd.DataFrame:
    candidate_paths = [
        geometry_root / dataset / "per_label_embedding_compactness.tsv",
        geometry_root / "per_label_embedding_compactness.tsv",
    ]
    for path in candidate_paths:
        if path.exists():
            df = read_tsv(path)
            break
    else:
        raise FileNotFoundError(
            f"Could not find per_label_embedding_compactness.tsv under {geometry_root}"
        )
    df = df.copy()
    df["category"] = df["go_term"].map(category_map).fillna("Unmapped")
    return df.loc[df["category"].ne("Unmapped")].copy()


def load_diversity_table(dataset: str, category_map: dict[str, str]) -> pd.DataFrame:
    df = read_tsv(DIVERSITY_ROOT / dataset / "diversity_fast" / "label_diversity_results.tsv")
    df = df.copy()
    df["category"] = df["go_term"].map(category_map).fillna("Unmapped")
    return df.loc[df["category"].ne("Unmapped")].copy()


def join_label_tables(dataset: str, category_map: dict[str, str], geometry_root: Path) -> pd.DataFrame:
    ap = load_ap_table(dataset)
    geom = load_geometry_table(geometry_root, dataset, category_map)
    div = load_diversity_table(dataset, category_map)

    merged = (
        ap.merge(
            geom[
                [
                    "go_term",
                    "n_clusters",
                    "mean_cosine_to_label_centroid",
                    "median_cosine_to_label_centroid",
                    "std_cosine_to_label_centroid",
                ]
            ],
            on="go_term",
            how="inner",
        )
        .merge(
            div[
                [
                    "go_term",
                    "observed_median_distance",
                    "effect_observed_minus_null_mean",
                    "p_greater_more_diverse",
                    "p_two_sided",
                    "n_valid_permutations",
                ]
            ],
            on="go_term",
            how="inner",
        )
    )
    merged["log_support"] = np.log10(merged["support"].to_numpy(dtype=float))
    merged["compactness"] = merged["mean_cosine_to_label_centroid"]
    merged["diversity"] = merged["observed_median_distance"]
    return merged


def design_matrix(df: pd.DataFrame, predictors: list[str], add_category_fe: bool) -> tuple[np.ndarray, list[str]]:
    cols = ["Intercept"]
    matrices = [np.ones((len(df), 1), dtype=float)]
    for pred in predictors:
        matrices.append(df[[pred]].to_numpy(dtype=float))
        cols.append(pred)

    if add_category_fe:
        dummies = pd.get_dummies(df["category"], prefix="cat", drop_first=True)
        if not dummies.empty:
            matrices.append(dummies.to_numpy(dtype=float))
            cols.extend(dummies.columns.tolist())

    X = np.column_stack(matrices) if len(matrices) > 1 else matrices[0]
    return X, cols


@dataclass
class OLSResult:
    name: str
    columns: list[str]
    beta: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    r2: float
    adj_r2: float
    n: int
    df_resid: int
    sse: float


def fit_ols(df: pd.DataFrame, y_col: str, x_cols: list[str], name: str, add_category_fe: bool = False) -> OLSResult:
    y = df[y_col].to_numpy(dtype=float)
    X, columns = design_matrix(df, x_cols, add_category_fe)

    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    resid = y - y_hat
    n, p = X.shape
    df_resid = n - p
    sse = float(np.sum(resid**2))
    sst = float(np.sum((y - y.mean()) ** 2))
    sigma2 = sse / df_resid
    xtx_inv = np.linalg.inv(X.T @ X)
    cov = sigma2 * xtx_inv
    se = np.sqrt(np.diag(cov))
    tvals = beta / se
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df_resid)
    r2 = float("nan") if sst == 0.0 else 1.0 - (sse / sst)
    adj_r2 = float("nan") if df_resid <= 0 else 1.0 - ((1.0 - r2) * (n - 1) / df_resid)
    return OLSResult(
        name=name,
        columns=columns,
        beta=beta,
        se=se,
        t=tvals,
        p=pvals,
        r2=r2,
        adj_r2=adj_r2,
        n=n,
        df_resid=df_resid,
        sse=sse,
    )


def nested_f_test(restricted: OLSResult, full: OLSResult) -> tuple[float, float, int, int]:
    df_num = restricted.df_resid - full.df_resid
    df_den = full.df_resid
    if df_num <= 0 or df_den <= 0:
        return float("nan"), float("nan"), df_num, df_den
    num = (restricted.sse - full.sse) / df_num
    den = full.sse / df_den
    if den <= 0:
        return float("nan"), float("nan"), df_num, df_den
    f_stat = num / den
    p_val = stats.f.sf(f_stat, df_num, df_den)
    return float(f_stat), float(p_val), df_num, df_den


def residualize(df: pd.DataFrame, y_col: str, x_cols: list[str], add_category_fe: bool = False) -> np.ndarray:
    y = df[y_col].to_numpy(dtype=float)
    X, _ = design_matrix(df, x_cols, add_category_fe)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - (X @ beta)


def add_centered_terms(df: pd.DataFrame, col: str, centered_col: str, squared_col: str) -> pd.DataFrame:
    out = df.copy()
    values = out[col].to_numpy(dtype=float)
    centered = values - values.mean()
    out[centered_col] = centered
    out[squared_col] = centered**2
    return out


def print_result(result: OLSResult) -> None:
    print(f"\n{result.name}")
    print(f"n = {result.n}, df_resid = {result.df_resid}, R^2 = {result.r2:.4f}, adj. R^2 = {result.adj_r2:.4f}")
    print("term\tbeta\tse\tt\tp")
    for term, beta, se, tval, pval in zip(result.columns, result.beta, result.se, result.t, result.p, strict=True):
        print(f"{term}\t{beta:.6f}\t{se:.6f}\t{tval:.3f}\t{pval:.3e}")


def savefig(fig, stem: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from thesis_figure_style import apply_thesis_figure_style

    apply_thesis_figure_style()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_partial_residuals(
    df: pd.DataFrame,
    *,
    add_category_fe: bool,
    title: str,
    stem: str,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    compact_resid = residualize(df, "compactness", ["log_support"], add_category_fe=add_category_fe)
    diversity_resid = residualize(df, "diversity", ["log_support"], add_category_fe=add_category_fe)

    tmp = df.copy()
    tmp["compact_resid"] = compact_resid
    tmp["diversity_resid"] = diversity_resid

    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    for category in sorted(tmp["category"].dropna().unique()):
        sub = tmp.loc[tmp["category"].eq(category)]
        ax.scatter(
            sub["diversity_resid"],
            sub["compact_resid"],
            s=44,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.5,
            label=category,
        )

    x = tmp["diversity_resid"].to_numpy(dtype=float)
    y = tmp["compact_resid"].to_numpy(dtype=float)
    slope, intercept, rvalue, _, _ = stats.linregress(x, y)
    q2, q1, q0 = np.polyfit(x, y, 2)
    grid = np.linspace(float(x.min()), float(x.max()), 200)
    ax.plot(grid, intercept + slope * grid, color="#111827", lw=2.0)
    ax.plot(grid, q2 * grid**2 + q1 * grid + q0, color="#B91C1C", lw=1.8, ls="--")
    ax.axhline(0.0, color="#9CA3AF", lw=1.0, ls="--")
    ax.axvline(0.0, color="#9CA3AF", lw=1.0, ls="--")
    ax.set_xlabel("Diversity residualized on support")
    ax.set_ylabel("Compactness residualized on support")
    ax.set_title(title)
    ax.text(
        0.03,
        0.97,
        f"slope = {slope:.3f}\nr = {rvalue:.3f}\nR$^2$ = {rvalue**2:.3f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D0D0D0", alpha=0.92),
    )
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="best")
    ax.grid(color="#D8D8D8", linewidth=0.8, alpha=0.55)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    savefig(fig, stem)


def category_specific_regressions(df: pd.DataFrame, add_category_fe: bool) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for category in sorted(df["category"].dropna().unique()):
        sub = df.loc[df["category"].eq(category)].copy()
        if len(sub) < 6:
            continue
        model = fit_ols(
            sub,
            y_col="compactness",
            x_cols=["log_support", "diversity"],
            name=f"Compactness ~ log10(support) + diversity | {category}",
            add_category_fe=False,
        )
        div_idx = model.columns.index("diversity")
        rows.append(
            {
                "category": category,
                "n": model.n,
                "r2": model.r2,
                "adj_r2": model.adj_r2,
                "diversity_beta": float(model.beta[div_idx]),
                "diversity_se": float(model.se[div_idx]),
                "diversity_t": float(model.t[div_idx]),
                "diversity_p": float(model.p[div_idx]),
                "log_support_beta": float(model.beta[model.columns.index("log_support")]),
                "log_support_p": float(model.p[model.columns.index("log_support")]),
            }
        )
    return pd.DataFrame(rows)


def quantile_extremes_check(df: pd.DataFrame, n_bins: int = 4) -> pd.DataFrame:
    tmp = df.copy()
    tmp["diversity_bin"] = pd.qcut(tmp["diversity"], q=n_bins, duplicates="drop")
    summary = (
        tmp.groupby(["category", "diversity_bin"], as_index=False)
        .agg(
            n=("go_term", "size"),
            mean_diversity=("diversity", "mean"),
            mean_compactness=("compactness", "mean"),
            mean_support=("support", "mean"),
        )
        .sort_values(["category", "mean_diversity"])
        .reset_index(drop=True)
    )
    return summary


def pairwise_correlations(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for i, x_col in enumerate(cols):
        for y_col in cols[i + 1 :]:
            x = df[x_col].to_numpy(dtype=float)
            y = df[y_col].to_numpy(dtype=float)
            rows.append(
                {
                    "x": x_col,
                    "y": y_col,
                    "pearson_r": stats.pearsonr(x, y).statistic,
                    "pearson_p": stats.pearsonr(x, y).pvalue,
                    "spearman_r": stats.spearmanr(x, y).statistic,
                    "spearman_p": stats.spearmanr(x, y).pvalue,
                }
            )
    return pd.DataFrame(rows)


def summarize_compactness_shift(
    base_df: pd.DataFrame,
    compare_df: pd.DataFrame,
) -> pd.DataFrame:
    merged = base_df[["go_term", "category", "compactness"]].merge(
        compare_df[["go_term", "category", "compactness"]],
        on="go_term",
        suffixes=("_base", "_compare"),
        how="inner",
    )
    merged["delta_compactness"] = merged["compactness_compare"] - merged["compactness_base"]
    summary = (
        merged.groupby("category_base", as_index=False)
        .agg(
            n=("go_term", "size"),
            base_mean=("compactness_base", "mean"),
            compare_mean=("compactness_compare", "mean"),
            delta_mean=("delta_compactness", "mean"),
            delta_median=("delta_compactness", "median"),
        )
        .sort_values("delta_mean", ascending=False)
        .rename(columns={"category_base": "category"})
    )
    overall = pd.DataFrame(
        [
            {
                "category": "OVERALL",
                "n": len(merged),
                "base_mean": merged["compactness_base"].mean(),
                "compare_mean": merged["compactness_compare"].mean(),
                "delta_mean": merged["delta_compactness"].mean(),
                "delta_median": merged["delta_compactness"].median(),
            }
        ]
    )
    return pd.concat([overall, summary], ignore_index=True)


def zscore(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        values = out[col].to_numpy(dtype=float)
        sd = values.std(ddof=0)
        if sd == 0.0:
            out[col] = 0.0
        else:
            out[col] = (values - values.mean()) / sd
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test whether compactness is explained by support and diversity, with optional category fixed effects."
    )
    parser.add_argument("--dataset", default="id0.5", choices=["id0.5", "id0.3"])
    parser.add_argument(
        "--with-category-fe",
        action="store_true",
        help="Add category fixed effects to all models.",
    )
    parser.add_argument(
        "--standardized",
        action="store_true",
        help="Also print standardized coefficients.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip figure generation and only print model summaries.",
    )
    parser.add_argument(
        "--geometry-root",
        default=str(GEOMETRY_ROOT),
        help="Root directory containing per-label embedding compactness tables.",
    )
    parser.add_argument(
        "--compare-geometry-root",
        default=None,
        help="Optional second geometry root to compare compactness against.",
    )
    args = parser.parse_args()

    category_map = load_label_categories()
    geometry_root = Path(args.geometry_root)
    df = join_label_tables(args.dataset, category_map, geometry_root).copy()
    df = df.loc[df["support"].gt(0)].copy()

    if args.compare_geometry_root:
        compare_root = Path(args.compare_geometry_root)
        compare_df = join_label_tables(args.dataset, category_map, compare_root).copy()
        compare_df = compare_df.loc[compare_df["support"].gt(0)].copy()
        shift_df = summarize_compactness_shift(df, compare_df)
        print("\nCompactness shift versus comparison geometry root:")
        print(shift_df.to_string(index=False))

    # Main thesis-facing model: does diversity explain compactness after controlling for support?
    m_support = fit_ols(
        df,
        y_col="compactness",
        x_cols=["log_support"],
        name="Compactness ~ log10(support)",
        add_category_fe=args.with_category_fe,
    )
    m_diversity = fit_ols(
        df,
        y_col="compactness",
        x_cols=["diversity"],
        name="Compactness ~ diversity",
        add_category_fe=args.with_category_fe,
    )
    m_both = fit_ols(
        df,
        y_col="compactness",
        x_cols=["log_support", "diversity"],
        name="Compactness ~ log10(support) + diversity",
        add_category_fe=args.with_category_fe,
    )
    df = add_centered_terms(df, "diversity", "diversity_centered", "diversity_centered_sq")
    m_quadratic = fit_ols(
        df,
        y_col="compactness",
        x_cols=["log_support", "diversity_centered", "diversity_centered_sq"],
        name="Compactness ~ log10(support) + centered diversity + centered diversity^2",
        add_category_fe=args.with_category_fe,
    )

    print_result(m_support)
    print_result(m_diversity)
    print_result(m_both)
    print_result(m_quadratic)

    f_stat, p_val, df_num, df_den = nested_f_test(m_support, m_both)
    print(
        f"\nNested test: adding diversity beyond support "
        f"(F({df_num}, {df_den}) = {f_stat:.3f}, p = {p_val:.3e})"
    )

    f_stat2, p_val2, df_num2, df_den2 = nested_f_test(m_diversity, m_both)
    print(
        f"Nested test: adding support beyond diversity "
        f"(F({df_num2}, {df_den2}) = {f_stat2:.3f}, p = {p_val2:.3e})"
    )

    quad_term_idx = m_quadratic.columns.index("diversity_centered_sq")
    f_quad, p_quad, dfn_quad, dfd_quad = nested_f_test(m_both, m_quadratic)
    print(
        "Quadratic term check: "
        f"beta = {m_quadratic.beta[quad_term_idx]:.6f}, "
        f"p = {m_quadratic.p[quad_term_idx]:.3e}"
    )
    print(
        f"Nested test: adding quadratic diversity term "
        f"(F({dfn_quad}, {dfd_quad}) = {f_quad:.3f}, p = {p_quad:.3e})"
    )

    cat_df = category_specific_regressions(df, add_category_fe=args.with_category_fe)
    if not cat_df.empty:
        print("\nCategory-specific regressions: Compactness ~ log10(support) + diversity")
        print(cat_df.to_string(index=False))

    quant_df = quantile_extremes_check(df)
    print("\nCategory x diversity-bin means:")
    print(quant_df.to_string(index=False))

    corr_df = pairwise_correlations(df, ["ap_mean", "support", "log_support", "compactness", "diversity"])
    print("\nPairwise correlations:")
    print(corr_df.to_string(index=False))

    ap_support_raw = fit_ols(
        df,
        y_col="ap_mean",
        x_cols=["support"],
        name="AP ~ support",
        add_category_fe=args.with_category_fe,
    )
    ap_support = fit_ols(
        df,
        y_col="ap_mean",
        x_cols=["log_support"],
        name="AP ~ log10(support)",
        add_category_fe=args.with_category_fe,
    )
    ap_compact = fit_ols(
        df,
        y_col="ap_mean",
        x_cols=["compactness"],
        name="AP ~ compactness",
        add_category_fe=args.with_category_fe,
    )
    ap_both = fit_ols(
        df,
        y_col="ap_mean",
        x_cols=["log_support", "compactness"],
        name="AP ~ log10(support) + compactness",
        add_category_fe=args.with_category_fe,
    )
    ap_with_div = fit_ols(
        df,
        y_col="ap_mean",
        x_cols=["log_support", "compactness", "diversity"],
        name="AP ~ log10(support) + compactness + diversity",
        add_category_fe=args.with_category_fe,
    )

    print_result(ap_support_raw)
    print_result(ap_support)
    print_result(ap_compact)
    print_result(ap_both)
    print_result(ap_with_div)

    f_ap, p_ap, dfn_ap, dfd_ap = nested_f_test(ap_support, ap_both)
    print(
        f"\nNested test: adding compactness beyond support "
        f"(F({dfn_ap}, {dfd_ap}) = {f_ap:.3f}, p = {p_ap:.3e})"
    )
    f_ap2, p_ap2, dfn_ap2, dfd_ap2 = nested_f_test(ap_compact, ap_both)
    print(
        f"Nested test: adding support beyond compactness "
        f"(F({dfn_ap2}, {dfd_ap2}) = {f_ap2:.3f}, p = {p_ap2:.3e})"
    )
    f_ap3, p_ap3, dfn_ap3, dfd_ap3 = nested_f_test(ap_both, ap_with_div)
    print(
        f"Nested test: adding diversity beyond support + compactness "
        f"(F({dfn_ap3}, {dfd_ap3}) = {f_ap3:.3f}, p = {p_ap3:.3e})"
    )

    if args.standardized:
        zdf = zscore(df, ["compactness", "log_support", "diversity"])
        m_z = fit_ols(
            zdf,
            y_col="compactness",
            x_cols=["log_support", "diversity"],
            name="Standardized compactness ~ log10(support) + diversity",
            add_category_fe=args.with_category_fe,
        )
        print_result(m_z)

    if not args.skip_plots:
        plot_partial_residuals(
            df,
            add_category_fe=args.with_category_fe,
            title="Partial residuals: compactness vs diversity after removing support",
            stem="compactness_partial_residuals_support_diversity",
        )

    out_path = ROOT / "docs/thesis/tables/compactness_support_diversity_regression.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_cols = [
        "go_term",
        "category",
        "support",
        "log_support",
        "compactness",
        "diversity",
        "diversity_centered",
        "diversity_centered_sq",
        "ap_mean",
        "n_clusters",
    ]
    df.loc[:, summary_cols].to_csv(out_path, sep="\t", index=False)
    print(f"\nWrote merged analysis table to {out_path}")

    ap_out_path = ROOT / "docs/thesis/tables/ap_support_compactness_diversity_regression.tsv"
    ap_summary = df[
        [
            "go_term",
            "category",
            "support",
            "log_support",
            "ap_mean",
            "compactness",
            "diversity",
            "n_clusters",
        ]
    ].copy()
    ap_summary.to_csv(ap_out_path, sep="\t", index=False)
    print(f"Wrote AP analysis table to {ap_out_path}")


if __name__ == "__main__":
    main()
