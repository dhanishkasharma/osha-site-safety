from pathlib import Path
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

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

# Ordered according to tie-breaking rules in labelling_guide.md
CAUSE_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "Collapse / cave-in",
        re.compile(
            r"\b(?:cave[- ]?in|caved in|collapse[sd]?|collapsing|trench wall|"
            r"excavation wall|earth fell|soil collapsed|wall fell|roof collapsed|"
            r"scaffold collapsed|formwork collapsed|structural failure)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Electrocution / electrical contact",
        re.compile(
            r"\b(?:electrocut\w*|electr\w+ shock|electric\w+ burn|arc flash|"
            r"energized|high[- ]?voltage|power\s?line|overhead line|"
            r"live wire|circuit|breaker|switchgear|480\s?v|240\s?v|120\s?v|"
            r"contacted.*(?:wire|line|cable|conductor|panel))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Thermal / chemical / fire",
        re.compile(
            r"\b(?:fire|flame[sd]?|burn(?:ed|s|ing)?|scald\w*|steam|explosion|"
            r"exploded|blast|flash fire|ignit\w*|chemical|acid|caustic|toxic|"
            r"fume[sd]?|vapor[sd]?|gas leak|carbon monoxide|asphyxiat\w*|"
            r"inhaled|inhalation|molten|hot tar|asphalt burn)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Fall from height",
        re.compile(
            r"\b(?:fell (?:from|off|through|into)|fall (?:from|off|through|into)|"
            r"fallen from|roof|skylight|ladder|scaffold|aerial lift|scissor lift|"
            r"bucket truck|elevated|floor opening|unguarded edge|mezzanine|"
            r"steel beam|joist|truss|platform|manhole|shaft|pit|"
            r"\d+\s*(?:feet|foot|ft)\s*(?:to the|onto|below|down))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Caught-in or -between",
        re.compile(
            r"\b(?:caught[- ]?(?:in|between|under)|pinch(?:ed)?|crush(?:ed|ing)?|"
            r"pinned (?:between|under|against|by)|squeez\w+|trapped (?:under|between|in)|"
            r"pulled into|entangl\w+|amputat\w*|severed|mangled|"
            r"rolled over|pinned beneath|blade|auger|roller|press|conveyor)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Struck-by object/equipment",
        re.compile(
            r"\b(?:struck by|hit by|struck against|backed over|backed into|"
            r"ran over|run over|falling object|flying|swinging load|dropped|"
            r"kicked back|kickback|ricochet|rebar|beam fell|pipe fell|"
            r"tree fell|branch fell|struck the|collided with|vehicle struck)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Slip / trip / same-level fall",
        re.compile(
            r"\b(?:slipped|tripped|slip and fall|trip and fall|same[- ]?level|"
            r"lost (?:his|her|their) footing|lost balance on (?:the )?(?:floor|ground|pavement)|"
            r"stumbled|wet floor|icy surface)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Other",
        re.compile(
            r"\b(?:heat\s?(?:stroke|exhaustion|stress)|hyperthermia|hypothermia|"
            r"drown\w*|heart attack|cardiac|seizure|overexertion|strain\w*|sprain|"
            r"lifting|sting|bitten|bee|spider|snake)\b",
            re.IGNORECASE,
        ),
    ),
]

EQUIPMENT_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("tower crane", re.compile(r"\btower crane\b", re.IGNORECASE)),
    ("mobile crane", re.compile(r"\b(?:mobile crane|crane|boom truck)\b", re.IGNORECASE)),
    ("excavator", re.compile(r"\b(?:excavator|trackhoe|backhoe|trencher)\b", re.IGNORECASE)),
    ("forklift", re.compile(r"\b(?:forklift|telehandler|powered industrial truck)\b", re.IGNORECASE)),
    ("aerial lift", re.compile(r"\b(?:aerial lift|scissor lift|boom lift|bucket truck|manlift)\b", re.IGNORECASE)),
    ("scaffold", re.compile(r"\b(?:scaffold|scaffolding)\b", re.IGNORECASE)),
    ("ladder", re.compile(r"\b(?:ladder|stepladder|extension ladder)\b", re.IGNORECASE)),
    ("power saw", re.compile(r"\b(?:table saw|circular saw|miter saw|chain\s?saw|power saw|band saw|saw)\b", re.IGNORECASE)),
    ("grinder", re.compile(r"\b(?:grinder|angle grinder)\b", re.IGNORECASE)),
    ("nail gun", re.compile(r"\b(?:nail gun|pneumatic nailer)\b", re.IGNORECASE)),
    ("drill", re.compile(r"\b(?:drill|auger)\b", re.IGNORECASE)),
    ("welder", re.compile(r"\b(?:welder|welding|cutting torch|torch)\b", re.IGNORECASE)),
    ("skid steer", re.compile(r"\b(?:skid steer|bobcat|front[- ]?end loader|loader)\b", re.IGNORECASE)),
    ("bulldozer", re.compile(r"\b(?:bulldozer|dozer|grader|compactor|asphalt roller)\b", re.IGNORECASE)),
    ("dump truck", re.compile(r"\b(?:dump truck|tractor[- ]?trailer|semi[- ]?truck|pickup truck|truck)\b", re.IGNORECASE)),
    ("conveyor", re.compile(r"\bconveyor\b", re.IGNORECASE)),
    ("power line", re.compile(r"\b(?:power\s?line|overhead line|high[- ]?voltage line)\b", re.IGNORECASE)),
    ("electrical panel", re.compile(r"\b(?:electrical panel|breaker|switchgear|transformer)\b", re.IGNORECASE)),
]


def assign_weak_label(text: str, rules: list[tuple[str, re.Pattern[str]]], default: str | None) -> str | None:
    """Return the first matching rule label for text, or default if none match."""
    if not isinstance(text, str):
        return default
    for label, pattern in rules:
        if pattern.search(text):
            return label
    return default


def train_and_predict(
    train_texts: pd.Series,
    train_labels: pd.Series,
    test_texts: pd.Series,
) -> pd.Series:
    """Fit TF-IDF + balanced LogisticRegression on weak labels and predict on test texts."""
    valid_mask = train_labels.notna()
    x_train = train_texts[valid_mask].astype(str)
    y_train = train_labels[valid_mask].astype(str)

    clf = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    clf.fit(x_train, y_train)
    preds = clf.predict(test_texts.astype(str))
    return pd.Series(preds, index=test_texts.index)


def main() -> None:
    """Train TF-IDF baseline classifiers using weak rules and predict on blind test set."""
    train_path = Path("data/train_remaining.csv")
    test_path = Path("data/test_150_blind.csv")
    out_path = Path("data/preds_baseline_150.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df["weak_cause"] = train_df["Abstract Text"].apply(
        lambda t: assign_weak_label(t, CAUSE_RULES, default=None)
    )
    train_df["weak_equipment"] = train_df["Abstract Text"].apply(
        lambda t: assign_weak_label(t, EQUIPMENT_RULES, default="none")
    )

    matched_causes = int(train_df["weak_cause"].notna().sum())
    print(f"Weak cause labels matched: {matched_causes}/{len(train_df)} rows")
    print("\nTraining weak `cause` distribution:")
    print(train_df["weak_cause"].value_counts().reindex(CAUSE_CLASSES, fill_value=0).to_string())

    pred_cause = train_and_predict(
        train_df["Abstract Text"], train_df["weak_cause"], test_df["Abstract Text"]
    )
    pred_equipment = train_and_predict(
        train_df["Abstract Text"], train_df["weak_equipment"], test_df["Abstract Text"]
    )

    out_df = test_df[["summary_nr", "Abstract Text"]].copy()
    out_df["cause"] = pred_cause
    out_df["equipment"] = pred_equipment
    out_df.to_csv(out_path, index=False)

    print(f"\nSaved baseline predictions to {out_path} ({len(out_df)} rows)")
    print("\nPredicted `cause` distribution on test_150_blind.csv:")
    print(out_df["cause"].value_counts().reindex(CAUSE_CLASSES, fill_value=0).to_string())
    print("\nPredicted `equipment` distribution (top 15) on test_150_blind.csv:")
    print(out_df["equipment"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
