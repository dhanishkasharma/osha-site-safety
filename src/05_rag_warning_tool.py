from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_PATH = Path("data/train_extracted.csv")
CHROMA_DIR = Path("data/chroma_db")
EVAL_20_OUT_PATH = Path("outputs/rag_20_queries_eval.csv")
COLLECTION_NAME = "osha_cases"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 3
DEFAULT_DISTANCE_THRESHOLD = 0.65

IGNORED_CONTROLS = {
    "",
    "none",
    "not stated",
    "unknown",
    "none specified",
    "n/a",
    "na",
    "not applicable",
}

SAMPLE_QUERIES = [
    "roofing work without fall protection",
    "trench excavation near utility lines",
    "operating a table saw",
]

EVAL_20_QUERIES = [
    "Shuttering for a bridge pier at 8 m height with a crane working nearby",
    "Roofing shingle installation on a steep two-story residential roof",
    "Deep trench excavation for sewer pipe near underground utility lines",
    "Erecting and planking tubular steel scaffolding at 20 feet",
    "Rigging and hoisting steel I-beams with a mobile crane near overhead power lines",
    "Troubleshooting an energized 480V electrical distribution panel",
    "Welding and torch cutting structural steel inside an enclosed tank",
    "Operating a table saw without a blade guard to rip plywood",
    "Working from a scissor lift near an elevated ceiling deck",
    "Demolishing an unbraced brick masonry wall with an excavator",
    "Unloading bundles of rebar from a flatbed trailer using a forklift",
    "Installing skylights on a commercial warehouse metal roof",
    "Backing a dump truck in a congested highway paving work zone",
    "Climbing an extension ladder while carrying roofing materials",
    "Clearing and cutting down storm-damaged trees near power lines",
    "Pouring concrete for elevated bridge deck formwork",
    "Clearing a jammed rock crusher conveyor belt during operation",
    "Grinding steel welds with a handheld angle grinder",
    "Working in a manhole with potential sewer gas accumulation",
    "Operating a pneumatic nail gun for residential wall framing",
]

# Explicit per-query relevance judgments against retrieved top-3 OSHA cases and controls
EVAL_20_JUDGMENTS: dict[int, tuple[str, str]] = {
    1: ("Partially Relevant", "Matched crane tip-over and swing-radius controls (220860423/220910020/220827372); missed 8m shuttering fall due to 'shuttering' vs 'formwork' terminology."),
    2: ("Relevant", "Directly retrieved residential roof fall cases and fall-protection harness controls."),
    3: ("Relevant", "Exact trench collapse near utility lines (220821169/220830038) with shoring/sloping/trench-box controls."),
    4: ("Relevant", "Exact tubular scaffold fall cases with scaffold inspection, secure planking, and fall-arrest controls."),
    5: ("Relevant", "Exact crane-boom overhead power-line electrocution cases and clearance controls."),
    6: ("Relevant", "Exact energized electrical panel/fuse contact cases with LOTO and electrical PPE controls."),
    7: ("Relevant", "Exact enclosed-tank welding/gas asphyxiation cases with confined-space testing and purging controls."),
    8: ("Relevant", "Exact table-saw kickback and unguarded blade injuries with anti-kickback and blade-guard controls."),
    9: ("Relevant", "Exact scissor-lift fall/clearance fatalities with guardrail, fall-protection, and overhead-clearance controls."),
    10: ("Relevant", "Exact masonry wall collapse during demolition with exclusion-zone and wall-bracing/shoring controls."),
    11: ("Relevant", "Exact forklift rebar-bundle slip/struck-by incident with load securement and rigging controls."),
    12: ("Relevant", "Exact roof skylight fall cases with skylight guard/cover and fall-protection controls."),
    13: ("Relevant", "Exact backing vehicle/dump-truck work-zone fatalities with spotter and backup-alarm controls."),
    14: ("Relevant", "Exact ladder slip while carrying materials with 3-points-of-contact and ladder-securement controls."),
    15: ("Relevant", "Exact tree-limb contact with overhead power lines and clearance/rigging controls."),
    16: ("Partially Relevant", "Lowest similarity (0.385, near 0.65 cutoff); captured elevated deck fall & shoring controls but lacked bridge-deck specificity."),
    17: ("Partially Relevant", "Top-1 hit wheel-loader run-over near rock crusher; ranks 2-3 hit exact conveyor LOTO & jam-clearance controls."),
    18: ("Relevant", "Highest similarity (0.645); exact angle-grinder kickback cases with machine-guard controls."),
    19: ("Relevant", "Exact manhole toxic-fume & ladder fall fatalities with atmospheric testing, ventilation, and respiratory PPE."),
    20: ("Relevant", "Exact framing pneumatic nail-gun ricochet injuries with eye/face PPE and trigger/discharge controls."),
}

_CACHED_MODEL: SentenceTransformer | None = None
_CACHED_COLLECTION: chromadb.Collection | None = None


def _clean_str(value: object, fallback: str) -> str:
    text = "" if pd.isna(value) else str(value).strip()
    return text if text else fallback


def get_embedding_model() -> SentenceTransformer:
    """Lazy-load and cache the SentenceTransformer embedding model (prefer local cache)."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        try:
            _CACHED_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
        except Exception:
            _CACHED_MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _CACHED_MODEL


def build_or_load_collection(
    data_path: Path = DATA_PATH,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 128,
) -> chromadb.Collection:
    """Build or load persistent ChromaDB collection, skipping indexing if already populated."""
    global _CACHED_COLLECTION
    if _CACHED_COLLECTION is not None:
        return _CACHED_COLLECTION

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0:
        print(f"Loaded existing ChromaDB collection '{collection_name}' ({collection.count()} cases).")
        _CACHED_COLLECTION = collection
        return collection

    if not data_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    df = df.dropna(subset=["Abstract Text"]).drop_duplicates(subset=["summary_nr"], keep="first")
    df = df.reset_index(drop=True)

    model = get_embedding_model()
    documents: list[str] = []
    metadatas: list[dict[str, str]] = []
    ids: list[str] = []

    for _, row in df.iterrows():
        summary_nr = _clean_str(row.get("summary_nr"), "unknown")
        abstract = _clean_str(row.get("Abstract Text"), "")
        cause = _clean_str(row.get("cause"), "not stated")
        activity = _clean_str(row.get("activity"), "not stated")
        equipment = _clean_str(row.get("equipment"), "none")
        missing_control = _clean_str(row.get("missing_control"), "not stated")
        severity = _clean_str(row.get("Degree of Injury"), "Unknown")

        doc_text = (
            f"Cause: {cause} | Activity: {activity} | Equipment: {equipment} | "
            f"Missing Control: {missing_control}\nAbstract: {abstract}"
        )
        documents.append(doc_text)
        metadatas.append(
            {
                "summary_nr": summary_nr,
                "cause": cause,
                "activity": activity,
                "equipment": equipment,
                "missing_control": missing_control,
                "Degree of Injury": severity,
            }
        )
        ids.append(summary_nr)

    print(f"Indexing {len(documents)} OSHA cases into '{collection_name}' at {chroma_dir}...")
    for start in range(0, len(documents), batch_size):
        end = start + batch_size
        batch_docs = documents[start:end]
        batch_embs = model.encode(batch_docs, normalize_embeddings=True, show_progress_bar=False).tolist()
        collection.add(
            ids=ids[start:end],
            documents=batch_docs,
            embeddings=batch_embs,
            metadatas=metadatas[start:end],
        )

    print(f"Finished indexing {collection.count()} cases.")
    _CACHED_COLLECTION = collection
    return collection


def _extract_abstract_excerpt(doc_text: str, max_chars: int = 180) -> str:
    """Extract a concise excerpt of the indexed Abstract Text."""
    marker = "\nAbstract: "
    abstract = doc_text.split(marker, 1)[1] if marker in doc_text else doc_text
    abstract = " ".join(abstract.split())
    if len(abstract) <= max_chars:
        return abstract
    return abstract[: max_chars - 3].rstrip() + "..."


def _retrieve_and_format(
    task_query: str,
    top_k: int = DEFAULT_TOP_K,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
) -> dict:
    """Retrieve top-k OSHA cases and return structured metadata plus formatted warning text."""
    query = task_query.strip()
    if not query:
        return {
            "query": query,
            "matched_cases": [],
            "best_distance": None,
            "within_threshold": False,
            "fatal_count": 0,
            "controls": [],
            "warning_text": "No task description provided.",
        }

    collection = build_or_load_collection()
    model = get_embedding_model()
    query_emb = model.encode([query], normalize_embeddings=True, show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_emb,
        n_results=top_k,
        include=["metadatas", "distances", "documents"],
    )

    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    documents = results.get("documents", [[]])[0]
    best_distance = float(distances[0]) if distances else None

    if not metadatas or best_distance is None or best_distance > distance_threshold:
        best_dist_str = f"{best_distance:.3f}" if best_distance is not None else "N/A"
        warning_text = (
            f"=== PRE-TASK SAFETY WARNING ===\n"
            f"Task Query: {query}\n"
            f"Status: NO CLOSE HISTORICAL MATCH FOUND "
            f"(best cosine distance = {best_dist_str} > threshold {distance_threshold:.2f}).\n"
            "No historical OSHA cases met the similarity threshold; refusing to guess controls.\n"
            "Recommendation: Refine the task/equipment description or consult site-specific SOPs."
        )
        return {
            "query": query,
            "matched_cases": [],
            "best_distance": best_distance,
            "within_threshold": False,
            "fatal_count": 0,
            "controls": [],
            "warning_text": warning_text,
        }

    matched_cases = [
        (meta, float(dist), doc)
        for meta, dist, doc in zip(metadatas, distances, documents)
        if dist <= distance_threshold
    ]

    fatal_count = sum(
        1 for meta, _, _ in matched_cases if meta.get("Degree of Injury", "").strip().lower() == "fatal"
    )

    controls_to_cases: dict[str, list[str]] = defaultdict(list)
    canonical_control_label: dict[str, str] = {}
    for meta, _, _ in matched_cases:
        ctrl = meta.get("missing_control", "").strip()
        key = ctrl.lower()
        if key not in IGNORED_CONTROLS:
            canonical_control_label.setdefault(key, ctrl)
            controls_to_cases[key].append(meta.get("summary_nr", "unknown"))

    checklist_labels = [canonical_control_label[k] for k in controls_to_cases]

    lines = [
        "=== PRE-TASK SAFETY WARNING (GROUNDED IN OSHA HISTORICAL CASES) ===",
        f"Task Query: {query}",
        f"Matched Cases: {len(matched_cases)} (Fatal: {fatal_count}/{len(matched_cases)}, "
        f"distance <= {distance_threshold:.2f})",
        "",
        "Required Controls Checklist (cited from retrieved cases):",
    ]

    if controls_to_cases:
        for key, case_ids in controls_to_cases.items():
            unique_ids = ", ".join(dict.fromkeys(case_ids))
            lines.append(f"  [ ] {canonical_control_label[key]}  (cited in summary_nr: {unique_ids})")
    else:
        lines.append("  - None explicitly documented in the retrieved historical abstracts.")

    lines.append("")
    lines.append("Retrieved Historical OSHA Cases:")
    for rank, (meta, dist, doc) in enumerate(matched_cases, start=1):
        sim = 1.0 - dist
        lines.append(
            f"  {rank}. summary_nr={meta.get('summary_nr')} | "
            f"severity={meta.get('Degree of Injury')} | "
            f"similarity={sim:.3f} (dist={dist:.3f})\n"
            f"     cause={meta.get('cause')} | equipment={meta.get('equipment')} | "
            f"missing_control={meta.get('missing_control')}\n"
            f"     excerpt: {_extract_abstract_excerpt(doc)}"
        )

    return {
        "query": query,
        "matched_cases": matched_cases,
        "best_distance": best_distance,
        "within_threshold": True,
        "fatal_count": fatal_count,
        "controls": checklist_labels,
        "warning_text": "\n".join(lines),
    }


def get_pre_task_warning(
    task_query: str,
    top_k: int = DEFAULT_TOP_K,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
) -> str:
    """Retrieve top-k OSHA cases and format a zero-hallucination pre-task safety warning."""
    return _retrieve_and_format(
        task_query=task_query,
        top_k=top_k,
        distance_threshold=distance_threshold,
    )["warning_text"]


def run_eval_20(
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_DISTANCE_THRESHOLD,
    out_path: Path = EVAL_20_OUT_PATH,
) -> pd.DataFrame:
    """Evaluate 20 realistic construction task queries and export results to CSV."""
    rows: list[dict] = []
    for idx, query in enumerate(EVAL_20_QUERIES, start=1):
        res = _retrieve_and_format(query, top_k=top_k, distance_threshold=threshold)
        matched = res["matched_cases"]
        top1_meta = matched[0][0] if matched else {}
        best_dist = res["best_distance"]
        best_sim = round(1.0 - best_dist, 4) if best_dist is not None else None

        if not res["within_threshold"]:
            judgment = "Low Confidence / Refused"
            notes = f"Best distance ({best_dist:.3f}) exceeded {threshold:.2f} threshold; refused to guess controls."
        else:
            judgment, notes = EVAL_20_JUDGMENTS.get(
                idx,
                ("Relevant", "Matched within similarity cutoff with grounded historical controls."),
            )

        rows.append(
            {
                "query_id": idx,
                "query": query,
                "matched_count": len(matched),
                "within_threshold": res["within_threshold"],
                "best_similarity": best_sim,
                "best_distance": round(best_dist, 4) if best_dist is not None else None,
                "relevance_judgment": judgment,
                "notes": notes,
                "fatal_count": res["fatal_count"],
                "top1_summary_nr": top1_meta.get("summary_nr", ""),
                "top1_severity": top1_meta.get("Degree of Injury", ""),
                "top1_cause": top1_meta.get("cause", ""),
                "top1_equipment": top1_meta.get("equipment", ""),
                "top1_missing_control": top1_meta.get("missing_control", ""),
                "retrieved_summary_nrs": "; ".join(
                    str(m.get("summary_nr", "")) for m, _, _ in matched
                ),
                "consolidated_controls": "; ".join(res["controls"]),
                "warning_text": res["warning_text"],
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(out_path, index=False)

    print(f"\nSaved 20-query evaluation to {out_path} ({len(eval_df)} rows, top_k={top_k}, threshold={threshold:.2f})")
    print("Relevance breakdown:", eval_df["relevance_judgment"].value_counts().to_dict())
    summary_cols = [
        "query_id",
        "matched_count",
        "best_similarity",
        "relevance_judgment",
        "fatal_count",
        "top1_summary_nr",
        "top1_cause",
    ]
    print(eval_df[summary_cols].to_string(index=False))
    return eval_df


def run_interactive_loop(top_k: int, threshold: float) -> None:
    """Prompt user for task queries until exit."""
    print("Interactive OSHA Pre-Task Warning CLI. Type 'quit' or 'exit' to stop.")
    while True:
        try:
            user_input = input("\nEnter task description: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_input or user_input.lower() in {"quit", "exit", "q"}:
            print("Exiting.")
            break
        print()
        print(get_pre_task_warning(user_input, top_k=top_k, distance_threshold=threshold))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OSHA Historical Case RAG Pre-Task Warning Tool")
    parser.add_argument("--query", type=str, default=None, help="Single pre-task query to evaluate.")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Number of similar cases to retrieve.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_DISTANCE_THRESHOLD,
        help="Maximum cosine distance allowed to consider a historical match valid.",
    )
    parser.add_argument("--samples", action="store_true", help="Run the 3 built-in sample queries.")
    parser.add_argument("--eval-20", action="store_true", help="Evaluate 20 realistic construction queries to CSV.")
    parser.add_argument("--interactive", action="store_true", help="Force interactive query loop.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_or_load_collection()

    if args.eval_20:
        run_eval_20(top_k=args.top_k, threshold=args.threshold)
        return

    if args.query:
        print(get_pre_task_warning(args.query, top_k=args.top_k, distance_threshold=args.threshold))
        return

    if args.interactive or (not args.samples and sys.stdin.isatty()):
        run_interactive_loop(top_k=args.top_k, threshold=args.threshold)
        return

    for sample in SAMPLE_QUERIES:
        print("\n" + get_pre_task_warning(sample, top_k=args.top_k, distance_threshold=args.threshold))


if __name__ == "__main__":
    main()
