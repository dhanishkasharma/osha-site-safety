from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

REQUIRED_COLUMNS = [
    "cause",
    "activity",
    "equipment",
    "missing_control",
    "Degree of Injury",
]

# Minimalistic pastel-pink / dark theme palette
BG_FIG = "#111116"
BG_AX = "#171720"
GRID_COLOR = "#2A2A36"
TEXT_PRIMARY = "#F7EDF2"
TEXT_MUTED = "#B6A6B0"
PINK_PRIMARY = "#F4A6C1"
PINK_BRIGHT = "#FF7EB6"
PINK_SOFT = "#F9D0DF"
SLATE_NONFATAL = "#4A4458"


def configure_dark_pastel_style() -> None:
    """Apply minimalistic dark-mode + pastel-pink styling to matplotlib."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial"],
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def truncate_label(label: str, max_len: int = 45) -> str:
    """Truncate labels longer than max_len characters with an ellipsis."""
    text = str(label)
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def load_and_validate(csv_path: Path) -> pd.DataFrame:
    """Load extracted dataset, validate schema, and normalize category fields."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"{csv_path} is missing required columns: {missing}.\n"
            f"Found columns: {list(df.columns)}\n"
            "Run `python src/03_llm_extraction_colab.py --data-dir data --only-train` "
            "to generate `data/train_extracted.csv` with `cause`, `activity`, `equipment`, "
            "and `missing_control`."
        )

    df = df.copy()
    for col in ("cause", "equipment"):
        fallback = "None" if col == "equipment" else "Not Stated"
        df[col] = (
            df[col]
            .fillna(fallback)
            .astype(str)
            .str.strip()
            .replace("", fallback)
            .str.lower()
            .str.title()
        )
    for col in ("activity", "missing_control"):
        df[col] = df[col].fillna("not stated").astype(str).str.strip().replace("", "not stated")

    df["is_fatal"] = df["Degree of Injury"].astype(str).str.strip().str.lower() == "fatal"
    return df


def summarize_frequency(series: pd.Series, top_n: int = 15) -> pd.DataFrame:
    """Return top_n value counts and percentage share."""
    counts = series.value_counts()
    total = len(series)
    return pd.DataFrame(
        {
            "count": counts.head(top_n),
            "pct": (counts.head(top_n) / total * 100).round(1),
        }
    )


def summarize_fatality_by(df: pd.DataFrame, group_col: str, min_count: int = 1) -> pd.DataFrame:
    """Compute incident count, fatal count, nonfatal count, and fatality rate (%) by group."""
    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            total=("is_fatal", "size"),
            fatal=("is_fatal", "sum"),
        )
        .assign(
            nonfatal=lambda d: d["total"] - d["fatal"],
            fatality_rate_pct=lambda d: (d["fatal"] / d["total"] * 100).round(1),
        )
    )
    grouped = grouped[grouped["total"] >= min_count]
    return grouped.sort_values(["fatality_rate_pct", "total"], ascending=[False, False])


def add_top_mean_annotation(ax: plt.Axes, mean_value: float, num_bars: int, label: str) -> None:
    """Draw a vertical dashed mean line with its label positioned cleanly above the top bar."""
    ax.axvline(mean_value, color=PINK_SOFT, linestyle="--", linewidth=1.2, alpha=0.9, zorder=3)
    ax.set_ylim(-0.6, num_bars + 0.15)
    ax.text(
        mean_value,
        num_bars - 0.35,
        label,
        color=PINK_SOFT,
        fontsize=8.5,
        fontweight="bold",
        ha="center",
        va="bottom",
    )


def plot_cause_distribution(cause_summary: pd.DataFrame, out_path: Path) -> None:
    """Plot horizontal bar chart of incident counts for the top 15 causes."""
    df_plot = cause_summary.head(15).sort_values("count", ascending=True)
    y_pos = range(len(df_plot))
    labels = [truncate_label(lbl, 45) for lbl in df_plot.index]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    colors = [PINK_BRIGHT if i == len(df_plot) - 1 else PINK_PRIMARY for i in range(len(df_plot))]
    bars = ax.barh(y_pos, df_plot["count"], color=colors, height=0.62, edgecolor="none")

    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=9)
    ax.xaxis.grid(True, alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0, df_plot["count"].max() * 1.22)
    ax.set_xlabel("Number of Incidents", fontsize=10, labelpad=8)
    ax.set_title("Top 15 Causes by Incident Volume", fontsize=13, fontweight="bold", loc="left", pad=12)

    for bar, pct in zip(bars, df_plot["pct"]):
        width = bar.get_width()
        ax.text(
            width + df_plot["count"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color=TEXT_PRIMARY,
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_severity_by_cause(cause_sev: pd.DataFrame, overall_fatal_rate: float, out_path: Path) -> None:
    """Plot Fatal vs Nonfatal counts alongside Fatality Rate (%) for the top 15 causes by volume."""
    top15 = cause_sev.sort_values("total", ascending=False).head(15)
    df_plot = top15.sort_values("fatality_rate_pct", ascending=True)
    y_pos = list(range(len(df_plot)))
    labels = [truncate_label(lbl, 45) for lbl in df_plot.index]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.5, 6.6),
        sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.05]},
    )

    ax1.barh(y_pos, df_plot["fatal"], color=PINK_BRIGHT, height=0.6, label="Fatal")
    ax1.barh(
        y_pos,
        df_plot["nonfatal"],
        left=df_plot["fatal"],
        color=SLATE_NONFATAL,
        height=0.6,
        label="Nonfatal",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_ylim(-0.6, len(df_plot) + 0.15)
    ax1.xaxis.grid(True, alpha=0.5)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Incident Volume (Fatal + Nonfatal)", fontsize=10, labelpad=8)
    ax1.set_title("Volume by Severity", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.legend(frameon=False, loc="lower right", fontsize=9)

    bars = ax2.barh(y_pos, df_plot["fatality_rate_pct"], color=PINK_PRIMARY, height=0.6)
    add_top_mean_annotation(ax2, overall_fatal_rate, len(df_plot), f"Dataset Mean ({overall_fatal_rate:.1f}%)")
    ax2.xaxis.grid(True, alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.set_xlim(0, 118)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_xlabel("Fatality Rate (%)", fontsize=10, labelpad=8)
    ax2.set_title("Lethality Rate by Cause", fontsize=11.5, fontweight="bold", loc="left", pad=10)

    for bar, total in zip(bars, df_plot["total"]):
        rate = bar.get_width()
        ax2.text(
            rate + 1.4,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}% (n={int(total)})",
            va="center",
            ha="left",
            fontsize=8.5,
            color=TEXT_PRIMARY,
        )

    fig.suptitle(
        "Severity vs. Volume Across Top 15 Incident Causes",
        fontsize=13.5,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_top_equipment_risks(equip_sev: pd.DataFrame, overall_fatal_rate: float, out_path: Path) -> None:
    """Plot top 12 equipment types ranked by fatality rate (excluding 'None')."""
    filtered = equip_sev[equip_sev.index.str.lower() != "none"].head(12)
    df_plot = filtered.sort_values("fatality_rate_pct", ascending=True)
    y_pos = list(range(len(df_plot)))
    labels = [truncate_label(lbl, 45) for lbl in df_plot.index]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    colors = [
        PINK_BRIGHT if r >= overall_fatal_rate else PINK_PRIMARY
        for r in df_plot["fatality_rate_pct"]
    ]
    bars = ax.barh(y_pos, df_plot["fatality_rate_pct"], color=colors, height=0.62)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    add_top_mean_annotation(ax, overall_fatal_rate, len(df_plot), f"Dataset Mean ({overall_fatal_rate:.1f}%)")

    ax.xaxis.grid(True, alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 118)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Fatality Rate (%)", fontsize=10, labelpad=8)
    ax.set_title(
        "Top Equipment Risks by Fatality Rate (min. 15 incidents, excl. 'None')",
        fontsize=12.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        rate = bar.get_width()
        ax.text(
            rate + 1.4,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}%  [{int(row['fatal'])}/{int(row['total'])}]",
            va="center",
            ha="left",
            fontsize=8.5,
            color=TEXT_PRIMARY,
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def print_exposure_bias_insights(
    df: pd.DataFrame,
    cause_sev: pd.DataFrame,
    equip_sev: pd.DataFrame,
) -> None:
    """Print concise analytical insights on volume vs. lethality and reporting bias."""
    overall_fatal_rate = df["is_fatal"].mean() * 100
    top15_causes = cause_sev.sort_values("total", ascending=False).head(15)
    top_vol_cause = top15_causes.iloc[0]
    top_lethal_cause = top15_causes.sort_values(["fatality_rate_pct", "total"], ascending=[False, False]).iloc[0]

    equip_no_none = equip_sev[equip_sev.index.str.lower() != "none"]
    low_vol_high_fatal = equip_no_none[
        (equip_no_none["total"] < equip_no_none["total"].median())
        & (equip_no_none["fatality_rate_pct"] > overall_fatal_rate)
    ]
    high_vol_equip = equip_no_none.sort_values("total", ascending=False).iloc[0]

    not_stated_mc = (df["missing_control"].str.lower() == "not stated").mean() * 100

    print("\n=== Key Exposure-Bias & Risk Insights ===")
    print(
        f"1. Severity Reporting Skew: {overall_fatal_rate:.1f}% of rows ({int(df['is_fatal'].sum())}/{len(df)}) "
        "are Fatal. OSHA investigation abstracts heavily under-represent nonfatal injuries and near-misses."
    )
    print(
        f"2. Volume vs. Lethality Mismatch (Top 15 Causes): Highest-volume cause is '{top_vol_cause.name}' "
        f"(n={int(top_vol_cause['total'])}, {top_vol_cause['fatality_rate_pct']:.1f}% fatal), whereas "
        f"highest-lethality cause among top 15 is '{top_lethal_cause.name}' "
        f"(n={int(top_lethal_cause['total'])}, {top_lethal_cause['fatality_rate_pct']:.1f}% fatal)."
    )
    if not low_vol_high_fatal.empty:
        top_hidden = low_vol_high_fatal.iloc[0]
        print(
            f"3. Low-Volume / High-Fatality Equipment: '{top_hidden.name}' appears in only "
            f"{int(top_hidden['total'])} incidents yet has a {top_hidden['fatality_rate_pct']:.1f}% fatality rate, "
            f"compared with highest-volume equipment '{high_vol_equip.name}' "
            f"(n={int(high_vol_equip['total'])}, {high_vol_equip['fatality_rate_pct']:.1f}% fatal)."
        )
    print(
        f"4. Control Documentation Gap: {not_stated_mc:.1f}% of abstracts have 'not stated' for missing_control, "
        "indicating narrative summaries frequently omit failed preventive barriers."
    )


def main() -> None:
    """Run risk analysis tables, charts, and exposure-bias summary on train_extracted.csv."""
    input_path = Path("data/train_extracted.csv")
    charts_dir = Path("outputs/charts")
    charts_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_validate(input_path)
    overall_fatal_rate = df["is_fatal"].mean() * 100

    print(f"Loaded {input_path}: {len(df):,} rows (Overall fatality rate: {overall_fatal_rate:.1f}%)")
    print(f"Unique normalized causes: {df['cause'].nunique():,} | Unique normalized equipment: {df['equipment'].nunique():,}")

    cause_freq = summarize_frequency(df["cause"], top_n=15)
    activity_freq = summarize_frequency(df["activity"], top_n=15)
    equipment_freq = summarize_frequency(df["equipment"], top_n=15)
    control_freq = summarize_frequency(df["missing_control"], top_n=15)

    print("\n=== Top 15 Causes ===")
    print(cause_freq.to_string())
    print("\n=== Top 15 Activities ===")
    print(activity_freq.to_string())
    print("\n=== Top 15 Equipment ===")
    print(equipment_freq.to_string())
    print("\n=== Top 15 Missing Controls ===")
    print(control_freq.to_string())

    cause_sev = summarize_fatality_by(df, "cause", min_count=1)
    top15_cause_sev = cause_sev.sort_values("total", ascending=False).head(15).sort_values(
        ["fatality_rate_pct", "total"], ascending=[False, False]
    )
    equip_sev = summarize_fatality_by(df, "equipment", min_count=15)

    print("\n=== Fatality Rate by Top 15 Causes (by volume) ===")
    print(top15_cause_sev.to_string())
    print("\n=== Fatality Rate by Equipment (n >= 15) ===")
    print(equip_sev.to_string())

    configure_dark_pastel_style()
    plot_cause_distribution(cause_freq, charts_dir / "cause_distribution.png")
    plot_severity_by_cause(cause_sev, overall_fatal_rate, charts_dir / "severity_by_cause.png")
    plot_top_equipment_risks(equip_sev, overall_fatal_rate, charts_dir / "top_equipment_risks.png")

    print(f"\nSaved charts to {charts_dir}/")
    print_exposure_bias_insights(df, cause_sev, equip_sev)


if __name__ == "__main__":
    main()
