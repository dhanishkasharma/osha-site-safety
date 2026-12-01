from pathlib import Path
import re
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

CANONICAL_CAUSE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("Collapse / cave-in", re.compile(r"\b(?:collapse|cave[- ]?in|caved|trench wall|structural failure)\b", re.I)),
    ("Electrocution / electrical contact", re.compile(r"\b(?:electrocut\w*|electric\w*|shock|energized|power\s?line|arc flash|voltage)\b", re.I)),
    ("Thermal / chemical / fire", re.compile(r"\b(?:fire|flame|burn|explosion|blast|chemical|acid|fume|vapor|asphyxiat\w*|inhal\w*|smoke|carbon monoxide|toxic|steam)\b", re.I)),
    ("Fall from height", re.compile(r"\b(?:fell|fall)\b.*\b(?:from|off|through|into|roof|ladder|scaffold|lift|height|elevation|floor|opening|skylight|bridge|beam|platform|hole|pit|shaft|tree)\b|\b(?:roof|ladder|scaffold|elevation|skylight)\b.*\b(?:fell|fall)\b", re.I)),
    ("Slip / trip / same-level fall", re.compile(r"\b(?:slip\w*|trip\w*|same[- ]?level)\b", re.I)),
    ("Caught-in or -between", re.compile(r"\b(?:caught|crush\w*|pinch\w*|pinned|squeez\w*|trapped|amputat\w*|pulled into|entangl\w*|rolled over|rollover|blade|nip point|conveyor)\b", re.I)),
    ("Struck-by object/equipment", re.compile(r"\b(?:struck|hit|ran over|run over|backed over|falling object|kickback|kicked back|flying|dropped|collided)\b", re.I)),
]

CANONICAL_ACTIVITY_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("Roofing", re.compile(r"\broof\w*\b", re.I)),
    ("Trenching / Excavation", re.compile(r"\b(?:trench\w*|excavat\w*|digging|sewer|drainage|pipe laying)\b", re.I)),
    ("Scaffolding", re.compile(r"\bscaffold\w*\b", re.I)),
    ("Tree Trimming / Logging", re.compile(r"\b(?:tree|limb|logging|felling|pruning|trimming|bucking|brush)\b", re.I)),
    ("Electrical Work", re.compile(r"\b(?:electric\w*|wiring|wire|panel|breaker|transformer|power\s?line|voltage|light)\b", re.I)),
    ("Crane / Rigging", re.compile(r"\b(?:crane|rigging|hoist\w*|lifting|sling)\b", re.I)),
    ("Welding / Hot Work", re.compile(r"\b(?:weld\w*|torch|brazing|solder\w*)\b", re.I)),
    ("Demolition", re.compile(r"\bdemolit\w*\b", re.I)),
    ("Equipment Maintenance / Repair", re.compile(r"\b(?:maint\w*|repair\w*|clean\w*|servicing|adjust\w*|troubleshoot\w*|inspect\w*|clearing jam|unjam\w*)\b", re.I)),
    ("Wood / Metal Cutting", re.compile(r"\b(?:saw|cutting|milling|grinding|drilling|machin\w*)\b", re.I)),
    ("Material Handling / Loading", re.compile(r"\b(?:material|load\w*|unload\w*|forklift|pallet|stack\w*|moving|carrying|lifting|rigging|freight)\b", re.I)),
    ("Concrete / Framing / Masonry", re.compile(r"\b(?:concrete|formwork|shuttering|framing|masonry|rebar|steel|drywall|painting|flooring|plumbing|ductwork|carpentry|paving)\b", re.I)),
    ("Vehicle / Equipment Operation", re.compile(r"\b(?:driv\w*|operat\w*|truck|tractor|backhoe|excavator|loader|dozer|mower)\b", re.I)),
    ("Walking / Site Cleanup", re.compile(r"\b(?:walk\w*|climb\w*|stand\w*|cleanup|sweeping|flagging)\b", re.I)),
]


def canonicalize_with_rules(text: str, rules: list[tuple[str, re.Pattern[str]]], default: str) -> str:
    """Map free-text extracted labels onto standardized taxonomy buckets."""
    cleaned = str(text).strip()
    if not cleaned or cleaned.lower() in {"not stated", "unknown", "none", "n/a"}:
        return default
    for label, pattern in rules:
        if pattern.search(cleaned):
            return label
    return default

# Editorial light-mode palette (pure white cards for #FDF8EC warm cream slides)
BG_FIG = "#FFFFFF"
BG_AX = "#FFFFFF"
BORDER_COLOR = "#CBD5E1"
GRID_COLOR = "#E2E8F0"
TEXT_PRIMARY = "#1E293B"
TEXT_MUTED = "#64748B"
SLATE_BLUE = "#4B648D"
SAFETY_ORANGE = "#F26430"
TEAL = "#2A9D8F"
SLATE_NONFATAL = "#CBD5E1"


def configure_editorial_light_style() -> None:
    """Apply clean light-mode editorial styling with pure white canvas and slate borders."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "figure.edgecolor": BORDER_COLOR,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": BORDER_COLOR,
            "axes.linewidth": 1.0,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.75,
            "font.sans-serif": ["DejaVu Sans", "Calibri", "Arial"],
            "axes.spines.top": True,
            "axes.spines.right": True,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
        }
    )


def save_editorial_figure(fig: plt.Figure, out_path: Path) -> None:
    """Save figure at 300 DPI with a crisp 1px slate-gray border around pure white canvas."""
    fig.patch.set_facecolor(BG_FIG)
    fig.patch.set_edgecolor(BORDER_COLOR)
    fig.patch.set_linewidth(1.2)
    fig.savefig(
        out_path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.22,
        facecolor=BG_FIG,
        edgecolor=BORDER_COLOR,
    )
    plt.close(fig)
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
    df["is_hospitalized"] = (~df["is_fatal"]) & df["Abstract Text"].fillna("").astype(str).str.contains(
        r"\b(?:hospital(?:ized|ization)?|admitted)\b",
        case=False,
        regex=True,
    )
    df["is_fatal_or_hosp"] = df["is_fatal"] | df["is_hospitalized"]
    df["cause_std"] = df["cause"].apply(lambda x: canonicalize_with_rules(x, CANONICAL_CAUSE_RULES, "Other"))
    df["activity_std"] = df["activity"].apply(
        lambda x: canonicalize_with_rules(x, CANONICAL_ACTIVITY_RULES, "Other / Unspecified")
    )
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
    ax.axvline(mean_value, color=TEAL, linestyle="--", linewidth=1.4, alpha=0.95, zorder=3)
    ax.set_ylim(-0.6, num_bars + 0.22)
    ax.text(
        mean_value,
        num_bars - 0.32,
        label,
        color=TEAL,
        fontsize=8.5,
        fontweight="bold",
        ha="center",
        va="bottom",
    )


def plot_cause_distribution(cause_summary: pd.DataFrame, out_path: Path) -> None:
    """Plot horizontal bar chart of incident counts across the 8 canonical cause classes."""
    df_plot = cause_summary.head(8).sort_values("count", ascending=True)
    y_pos = list(range(len(df_plot)))
    labels = [truncate_label(lbl, 45) for lbl in df_plot.index]

    fig, ax = plt.subplots(figsize=(10.2, 5.4))
    colors = [SAFETY_ORANGE if i >= len(df_plot) - 2 else SLATE_BLUE for i in range(len(df_plot))]
    bars = ax.barh(y_pos, df_plot["count"], color=colors, height=0.60, edgecolor="none")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, color=TEXT_PRIMARY)
    ax.xaxis.grid(True, alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_xlim(0, df_plot["count"].max() * 1.24)
    ax.set_xlabel("Number of Incidents", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title(
        "Incident Distribution by Canonical Cause (8-Class Taxonomy)",
        fontsize=12.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    for bar, pct in zip(bars, df_plot["pct"]):
        width = bar.get_width()
        ax.text(
            width + df_plot["count"].max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{int(width):,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

    plt.tight_layout()
    save_editorial_figure(fig, out_path)


def plot_severity_by_cause(cause_sev: pd.DataFrame, overall_fatal_rate: float, out_path: Path) -> None:
    """Plot Fatal vs Nonfatal counts alongside Fatality Rate (%) across canonical causes."""
    df_plot = cause_sev.sort_values("fatality_rate_pct", ascending=True)
    y_pos = list(range(len(df_plot)))
    labels = [truncate_label(lbl, 45) for lbl in df_plot.index]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(13.2, 5.6),
        sharey=True,
        gridspec_kw={"width_ratios": [1.0, 1.08]},
    )

    ax1.barh(y_pos, df_plot["fatal"], color=SAFETY_ORANGE, height=0.58, label="Fatal")
    ax1.barh(
        y_pos,
        df_plot["nonfatal"],
        left=df_plot["fatal"],
        color=TEAL,
        height=0.58,
        label="Nonfatal",
    )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5, color=TEXT_PRIMARY)
    ax1.set_ylim(-0.6, len(df_plot) + 0.22)
    ax1.xaxis.grid(True, alpha=0.85)
    ax1.set_axisbelow(True)
    ax1.set_xlim(0, df_plot["total"].max() * 1.12)
    ax1.set_xlabel("Incident Volume (Fatal + Nonfatal)", fontsize=10, fontweight="bold", labelpad=8)
    ax1.set_title("Volume by Severity", fontsize=11.5, fontweight="bold", loc="left", pad=10)
    ax1.legend(frameon=False, loc="lower right", fontsize=9)

    bar_colors = [
        SAFETY_ORANGE if r >= overall_fatal_rate else SLATE_BLUE
        for r in df_plot["fatality_rate_pct"]
    ]
    bars = ax2.barh(y_pos, df_plot["fatality_rate_pct"], color=bar_colors, height=0.58)
    add_top_mean_annotation(ax2, overall_fatal_rate, len(df_plot), f"Dataset Mean ({overall_fatal_rate:.1f}%)")
    ax2.xaxis.grid(True, alpha=0.85)
    ax2.set_axisbelow(True)
    ax2.set_xlim(0, 122)
    ax2.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_xlabel("Fatality Rate (%)", fontsize=10, fontweight="bold", labelpad=8)
    ax2.set_title("Lethality Rate by Cause", fontsize=11.5, fontweight="bold", loc="left", pad=10)

    for bar, total in zip(bars, df_plot["total"]):
        rate = bar.get_width()
        ax2.text(
            rate + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}% (n={int(total):,})",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

    fig.suptitle(
        "Severity vs. Volume Across 8 Canonical Incident Causes",
        fontsize=13.5,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.99,
    )
    plt.tight_layout()
    save_editorial_figure(fig, out_path)


def plot_top_equipment_risks(equip_sev: pd.DataFrame, overall_fatal_rate: float, out_path: Path) -> None:
    """Plot top 12 equipment types ranked by fatality rate (excluding 'None')."""
    filtered = equip_sev[equip_sev.index.str.lower() != "none"].head(12)
    df_plot = filtered.sort_values("fatality_rate_pct", ascending=True)
    y_pos = list(range(len(df_plot)))
    labels = [truncate_label(lbl, 45) for lbl in df_plot.index]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    colors = [
        SAFETY_ORANGE if r >= overall_fatal_rate else SLATE_BLUE
        for r in df_plot["fatality_rate_pct"]
    ]
    bars = ax.barh(y_pos, df_plot["fatality_rate_pct"], color=colors, height=0.62)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, color=TEXT_PRIMARY)
    add_top_mean_annotation(ax, overall_fatal_rate, len(df_plot), f"Dataset Mean ({overall_fatal_rate:.1f}%)")

    ax.xaxis.grid(True, alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 122)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Fatality Rate (%)", fontsize=10, fontweight="bold", labelpad=8)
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
            rate + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{rate:.1f}%  [{int(row['fatal'])}/{int(row['total'])}]",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

    plt.tight_layout()
    save_editorial_figure(fig, out_path)


def summarize_activity_cause_pairs(df: pd.DataFrame, min_count: int = 15) -> pd.DataFrame:
    """Compute fatality and nonfatal hospitalization rates by canonical (activity, cause) pairs."""
    grouped = (
        df.groupby(["activity_std", "cause_std"], dropna=False)
        .agg(
            total=("is_fatal", "size"),
            fatal=("is_fatal", "sum"),
            hospitalized_nonfatal=("is_hospitalized", "sum"),
            fatal_or_hosp=("is_fatal_or_hosp", "sum"),
        )
        .assign(
            fatality_rate_pct=lambda d: (d["fatal"] / d["total"] * 100).round(1),
            hospitalization_rate_pct=lambda d: (d["hospitalized_nonfatal"] / d["total"] * 100).round(1),
            fatal_or_hosp_rate_pct=lambda d: (d["fatal_or_hosp"] / d["total"] * 100).round(1),
        )
        .reset_index()
        .rename(columns={"activity_std": "activity", "cause_std": "cause"})
    )
    grouped = grouped[grouped["total"] >= min_count]
    return grouped.sort_values(
        ["fatal_or_hosp_rate_pct", "fatality_rate_pct", "total"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


SHORT_ACTIVITY_LABELS: dict[str, str] = {
    "Roofing": "Roofing",
    "Trenching / Excavation": "Trenching",
    "Scaffolding": "Scaffolding",
    "Tree Trimming / Logging": "Tree Logging",
    "Electrical Work": "Electrical",
    "Crane / Rigging": "Crane/Rigging",
    "Welding / Hot Work": "Welding/Hot Work",
    "Demolition": "Demolition",
    "Equipment Maintenance / Repair": "Equip. Maint.",
    "Wood / Metal Cutting": "Cutting/Machining",
    "Material Handling / Loading": "Material Handling",
    "Concrete / Framing / Masonry": "Concrete/Masonry",
    "Vehicle / Equipment Operation": "Equip. Operation",
    "Walking / Site Cleanup": "Cleanup/Walking",
    "Other / Unspecified": "Other Tasks",
}

SHORT_CAUSE_LABELS: dict[str, str] = {
    "Collapse / cave-in": "Cave-in",
    "Electrocution / electrical contact": "Electrocution",
    "Thermal / chemical / fire": "Thermal",
    "Fall from height": "Fall",
    "Slip / trip / same-level fall": "Slip/Trip",
    "Caught-in or -between": "Caught-in",
    "Struck-by object/equipment": "Struck-by",
    "Other": "Other",
}


def plot_activity_cause_risks(
    pair_df: pd.DataFrame,
    overall_fh_rate: float,
    out_path: Path,
) -> None:
    """Plot stacked Fatality + Hospitalization rates (%) for top 8 (activity, cause) pairs."""
    df_plot = pair_df.head(8).iloc[::-1].reset_index(drop=True)
    y_pos = list(range(len(df_plot)))
    labels = [
        f"{SHORT_ACTIVITY_LABELS.get(r['activity'], r['activity'])} | "
        f"{SHORT_CAUSE_LABELS.get(r['cause'], r['cause'])}"
        for _, r in df_plot.iterrows()
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.barh(y_pos, df_plot["fatality_rate_pct"], color=SAFETY_ORANGE, height=0.58, label="Fatal (%)")
    ax.barh(
        y_pos,
        df_plot["hospitalization_rate_pct"],
        left=df_plot["fatality_rate_pct"],
        color=TEAL,
        height=0.58,
        label="Nonfatal Hospitalized (%)",
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5, color=TEXT_PRIMARY)
    add_top_mean_annotation(
        ax,
        overall_fh_rate,
        len(df_plot),
        f"Mean Fatal+Hosp ({overall_fh_rate:.1f}%)",
    )

    ax.xaxis.grid(True, alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 122)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_xlabel("Share Ending in Death or Hospitalization (%)", fontsize=10, fontweight="bold", labelpad=8)
    ax.set_title(
        "Top 8 Activity–Cause Pairs by Death or Hospitalization Rate (min. 15 incidents)",
        fontsize=12.0,
        fontweight="bold",
        loc="left",
        pad=28,
    )
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=2,
        fontsize=9.5,
    )

    for idx, row in df_plot.iterrows():
        combined = float(row["fatal_or_hosp_rate_pct"])
        ax.text(
            combined + 1.5,
            idx,
            f"{combined:.1f}% (n={int(row['total'])})",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

    plt.tight_layout()
    save_editorial_figure(fig, out_path)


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

    cause_std_freq = summarize_frequency(df["cause_std"], top_n=8)
    cause_freq = summarize_frequency(df["cause"], top_n=15)
    activity_freq = summarize_frequency(df["activity"], top_n=15)
    equipment_freq = summarize_frequency(df["equipment"], top_n=15)
    control_freq = summarize_frequency(df["missing_control"], top_n=15)

    print("\n=== Canonical 8-Class Cause Distribution ===")
    print(cause_std_freq.to_string())
    print("\n=== Top 15 Raw Normalized Causes ===")
    print(cause_freq.to_string())
    print("\n=== Top 15 Activities ===")
    print(activity_freq.to_string())
    print("\n=== Top 15 Equipment ===")
    print(equipment_freq.to_string())
    print("\n=== Top 15 Missing Controls ===")
    print(control_freq.to_string())

    cause_std_sev = summarize_fatality_by(df, "cause_std", min_count=1)
    equip_sev = summarize_fatality_by(df, "equipment", min_count=15)
    pair_sev = summarize_activity_cause_pairs(df, min_count=15)

    pair_out_path = Path("outputs/activity_cause_risks.csv")
    pair_out_path.parent.mkdir(parents=True, exist_ok=True)
    pair_sev.to_csv(pair_out_path, index=False)

    overall_fh_rate = df["is_fatal_or_hosp"].mean() * 100
    print("\n=== Fatality Rate by Canonical Cause ===")
    print(cause_std_sev.to_string())
    print("\n=== Fatality Rate by Equipment (n >= 15) ===")
    print(equip_sev.to_string())
    print(f"\n=== Top 15 (Activity, Cause) Pairs by Death / Hospitalization Rate (n >= 15, saved to {pair_out_path}) ===")
    print(pair_sev.head(15).to_string(index=False))

    configure_editorial_light_style()
    plot_cause_distribution(cause_std_freq, charts_dir / "cause_distribution.png")
    plot_severity_by_cause(cause_std_sev, overall_fatal_rate, charts_dir / "severity_by_cause.png")
    plot_top_equipment_risks(equip_sev, overall_fatal_rate, charts_dir / "top_equipment_risks.png")
    plot_activity_cause_risks(pair_sev, overall_fh_rate, charts_dir / "activity_cause_risks.png")

    print(f"\nSaved charts to {charts_dir}/")
    print_exposure_bias_insights(df, cause_std_sev, equip_sev)


if __name__ == "__main__":
    main()
