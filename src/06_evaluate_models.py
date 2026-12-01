from pathlib import Path
import re
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    f1_score,
)

CAUSE_CLASSES = [
    "Fall from height",
    "Struck-by object/equipment",
    "Caught-in or -between",
    "Electrocution / electrical contact",
    "Collapse / cave-in",
    "Slip / trip / same-level fall",
    "Thermal / chemical / fire",
    "Other",
]

# Compatible OSHA Event type -> expected extracted cause(s) for structural consistency check
OSHA_EVENT_TO_EXPECTED_CAUSES: dict[str, set[str]] = {
    "Fall (from elevation)": {"Fall from height", "Electrocution / electrical contact"},
    "Caught in or between": {"Caught-in or -between", "Collapse / cave-in"},
    "Struck-by": {"Struck-by object/equipment", "Collapse / cave-in"},
    "Struck against": {"Struck-by object/equipment", "Caught-in or -between", "Slip / trip / same-level fall"},
    "Shock": {"Electrocution / electrical contact"},
    "Fall (same level)": {"Slip / trip / same-level fall", "Fall from height"},
    "Inhalation": {"Thermal / chemical / fire"},
    "Card-vascular/resp. fail.": {"Other"},
    "Rep. Motion/pressure": {"Other"},
    "Other": {"Other", "Thermal / chemical / fire", "Struck-by object/equipment", "Caught-in or -between"},
}


def normalize_text(value: object) -> str:
    """Normalize string values for fair exact comparison."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def tokenize(value: object) -> set[str]:
    """Split text into lowercase alphanumeric tokens."""
    norm = normalize_text(value)
    return {tok for tok in re.split(r"[^a-z0-9]+", norm) if tok}


def compute_token_f1(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Compute mean token-level F1 (%) between ground-truth and predicted short phrases."""
    scores: list[float] = []
    for t_val, p_val in zip(y_true, y_pred):
        t_toks = tokenize(t_val)
        p_toks = tokenize(p_val)
        if not t_toks and not p_toks:
            scores.append(1.0)
        elif not t_toks or not p_toks:
            scores.append(0.0)
        else:
            overlap = len(t_toks & p_toks)
            prec = overlap / len(p_toks)
            rec = overlap / len(t_toks)
            scores.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    return round(float(np.mean(scores) * 100), 2)


def compute_exact_match_pct(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Compute exact normalized match percentage."""
    t_norm = y_true.map(normalize_text)
    p_norm = y_pred.map(normalize_text)
    return round(float((t_norm == p_norm).mean() * 100), 2)


def evaluate_inter_annotator(a1_df: pd.DataFrame, a2_df: pd.DataFrame) -> dict[str, float]:
    """Compute IAA metrics on overlapping rows between Annotator 1 and Annotator 2."""
    merged = a1_df.merge(a2_df, on="summary_nr", suffixes=("_a1", "_a2"))
    cause_acc = round(float((merged["cause_a1"] == merged["cause_a2"]).mean() * 100), 2)
    cause_kappa = round(float(cohen_kappa_score(merged["cause_a1"], merged["cause_a2"])), 4)

    print(f"=== 1. Inter-Annotator Agreement (n={len(merged)} overlapping rows) ===")
    print(f"cause exact match : {cause_acc:.2f}% ({int((merged['cause_a1'] == merged['cause_a2']).sum())}/{len(merged)})")
    print(f"cause Cohen kappa : {cause_kappa:.4f}")

    iaa_metrics: dict[str, float] = {
        "n_overlap": float(len(merged)),
        "cause_exact_pct": cause_acc,
        "cause_kappa": cause_kappa,
    }
    for field in ("activity", "equipment", "missing_control"):
        exact_pct = compute_exact_match_pct(merged[f"{field}_a1"], merged[f"{field}_a2"])
        tok_f1 = compute_token_f1(merged[f"{field}_a1"], merged[f"{field}_a2"])
        iaa_metrics[f"{field}_exact_pct"] = exact_pct
        iaa_metrics[f"{field}_token_f1_pct"] = tok_f1
        print(f"{field:16s}  : exact={exact_pct:5.2f}% | token_F1={tok_f1:5.2f}%")

    disagreements = merged[merged["cause_a1"] != merged["cause_a2"]][
        ["summary_nr", "cause_a1", "cause_a2"]
    ]
    if not disagreements.empty:
        print("\nBorderline cause disagreements:")
        print(disagreements.to_string(index=False))

    return iaa_metrics


def evaluate_models_vs_gold(
    gold_df: pd.DataFrame,
    base_df: pd.DataFrame,
    llm_df: pd.DataFrame,
    out_csv: Path,
) -> pd.DataFrame:
    """Compare TF-IDF baseline and Qwen2.5-7B predictions field-by-field against Annotator 1."""
    df_base = gold_df.merge(base_df, on="summary_nr", suffixes=("_gold", "_pred"))
    df_llm = gold_df.merge(llm_df, on="summary_nr", suffixes=("_gold", "_pred"))

    rows: list[dict] = []
    models = [
        ("TF-IDF + LogReg", df_base, {"cause", "equipment"}),
        ("Qwen2.5-7B-4bit", df_llm, {"cause", "activity", "equipment", "missing_control"}),
    ]

    for field in ("cause", "activity", "equipment", "missing_control"):
        for model_name, merged_df, supported_fields in models:
            if field not in supported_fields:
                rows.append(
                    {
                        "field": field,
                        "model": model_name,
                        "n_eval": len(merged_df),
                        "exact_accuracy_pct": None,
                        "macro_f1_pct": None,
                        "weighted_f1_pct": None,
                        "cohen_kappa": None,
                        "token_f1_pct": None,
                        "notes": "Not predicted by baseline",
                    }
                )
                continue

            y_true = merged_df[f"{field}_gold"]
            y_pred = merged_df[f"{field}_pred"]

            if field == "cause":
                acc = round(float(accuracy_score(y_true, y_pred) * 100), 2)
                macro_f1 = round(float(f1_score(y_true, y_pred, labels=CAUSE_CLASSES, average="macro", zero_division=0) * 100), 2)
                weighted_f1 = round(float(f1_score(y_true, y_pred, labels=CAUSE_CLASSES, average="weighted", zero_division=0) * 100), 2)
                kappa = round(float(cohen_kappa_score(y_true, y_pred, labels=CAUSE_CLASSES)), 4)
                tok_f1 = compute_token_f1(y_true, y_pred)
                notes = "8-class controlled taxonomy"
            else:
                acc = compute_exact_match_pct(y_true, y_pred)
                macro_f1 = None
                weighted_f1 = None
                kappa = None
                tok_f1 = compute_token_f1(y_true, y_pred)
                notes = "Normalized exact & token F1"

            rows.append(
                {
                    "field": field,
                    "model": model_name,
                    "n_eval": len(merged_df),
                    "exact_accuracy_pct": acc,
                    "macro_f1_pct": macro_f1,
                    "weighted_f1_pct": weighted_f1,
                    "cohen_kappa": kappa,
                    "token_f1_pct": tok_f1,
                    "notes": notes,
                }
            )

    comp_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(out_csv, index=False)

    print("\n=== 2. Model Comparison vs. Human Gold (Annotator 1, n=150) ===")
    print(comp_df.to_string(index=False))

    for model_name, merged_df in (("TF-IDF + LogReg", df_base), ("Qwen2.5-7B-4bit", df_llm)):
        print(f"\n--- Per-Class `cause` Report: {model_name} ---")
        print(
            classification_report(
                merged_df["cause_gold"],
                merged_df["cause_pred"],
                labels=CAUSE_CLASSES,
                digits=3,
                zero_division=0,
            )
        )

    return comp_df


def run_osha_code_consistency_check(
    gt_df: pd.DataFrame,
    gold_df: pd.DataFrame,
    llm_df: pd.DataFrame,
) -> None:
    """Cross-check extracted cause labels against OSHA coded Event type and Nature of Injury."""
    merged = (
        gt_df[["summary_nr", "Event type", "Nature of Injury", "Degree of Injury", "fat_cause", "fall_ht"]]
        .merge(gold_df[["summary_nr", "cause"]].rename(columns={"cause": "cause_human"}), on="summary_nr")
        .merge(llm_df[["summary_nr", "cause"]].rename(columns={"cause": "cause_llm"}), on="summary_nr")
    )

    def _is_consistent(row, col: str) -> bool:
        expected = OSHA_EVENT_TO_EXPECTED_CAUSES.get(str(row["Event type"]).strip(), set())
        return row[col] in expected

    human_cons = merged.apply(lambda r: _is_consistent(r, "cause_human"), axis=1).mean() * 100
    llm_cons = merged.apply(lambda r: _is_consistent(r, "cause_llm"), axis=1).mean() * 100

    print("=== 3. Consistency Check vs. OSHA Original Coded Fields (n=150) ===")
    print(f"Human Gold (`cause`) vs. OSHA `Event type` compatibility : {human_cons:.1f}%")
    print(f"Qwen2.5-7B (`cause`) vs. OSHA `Event type` compatibility : {llm_cons:.1f}%")

    print("\nCross-tab: Qwen2.5-7B `cause` vs. OSHA `Event type`:")
    ct_event = pd.crosstab(merged["cause_llm"], merged["Event type"])
    print(ct_event.to_string())

    print("\nTop OSHA `Nature of Injury` per Qwen2.5-7B `cause`:")
    for cause_val, grp in merged.groupby("cause_llm"):
        top_natures = grp["Nature of Injury"].value_counts().head(3).to_dict()
        print(f"  {cause_val:34s} (n={len(grp):2d}): {top_natures}")


def main() -> None:
    """Run inter-annotator agreement, model comparison, and OSHA code consistency checks."""
    a1_df = pd.read_csv("data/test_150_for_annotator1.csv")
    a2_df = pd.read_csv("data/test_50_for_annotator2.csv")
    base_df = pd.read_csv("data/preds_baseline_150.csv")
    llm_df = pd.read_csv("data/preds_llm_150.csv")
    gt_df = pd.read_csv("data/test_150_ground_truth.csv")

    evaluate_inter_annotator(a1_df, a2_df)
    evaluate_models_vs_gold(a1_df, base_df, llm_df, Path("outputs/model_comparison.csv"))
    run_osha_code_consistency_check(gt_df, a1_df, llm_df)


if __name__ == "__main__":
    main()
