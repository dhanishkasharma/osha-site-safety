from pathlib import Path
import pandas as pd

ANNOTATION_COLUMNS = ["cause", "activity", "equipment", "missing_control"]


def main() -> None:
    """Create blank annotation sheets from data/test_150_blind.csv."""
    blind_path = Path("data/test_150_blind.csv")
    out_dir = Path("data")

    df = pd.read_csv(blind_path)
    for col in ANNOTATION_COLUMNS:
        df[col] = ""

    annotator1_path = out_dir / "test_150_for_annotator1.csv"
    annotator2_path = out_dir / "test_50_for_annotator2.csv"

    df.to_csv(annotator1_path, index=False)
    df.head(50).to_csv(annotator2_path, index=False)

    print(f"Loaded {blind_path}: {len(df)} rows")
    print(f"Columns: {list(df.columns)}")
    print(f"Saved {annotator1_path}: {len(df)} rows")
    print(f"Saved {annotator2_path}: {len(df.head(50))} rows")


if __name__ == "__main__":
    main()
