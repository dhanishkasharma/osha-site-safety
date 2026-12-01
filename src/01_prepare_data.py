from pathlib import Path
import pandas as pd


def main() -> None:
    """Prepare blind test, ground truth, and remaining training datasets from OSHA abstracts."""
    raw_path = Path("data/raw/OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv")
    out_dir = Path("data")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)

    df = df.dropna(subset=["Abstract Text"])
    df = df[df["Abstract Text"].astype(str).str.strip() != ""].copy()

    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    test_df = df.sample(n=150, random_state=42)
    train_df = df.drop(index=test_df.index)

    test_df[["summary_nr", "Abstract Text"]].to_csv(
        out_dir / "test_150_blind.csv", index=False
    )
    test_df.to_csv(out_dir / "test_150_ground_truth.csv", index=False)
    train_df.to_csv(out_dir / "train_remaining.csv", index=False)

    print(f"Saved data/test_150_blind.csv ({len(test_df)} rows)")
    print(f"Saved data/test_150_ground_truth.csv ({len(test_df)} rows)")
    print(f"Saved data/train_remaining.csv ({len(train_df)} rows)")


if __name__ == "__main__":
    main()
