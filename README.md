# OSHA Construction Safety Extraction & Pre-Task Warning RAG (Case 5)

## Overview & Problem Framing
Construction and industrial safety logs often contain rich narrative incident abstracts alongside inconsistent or coarse coded fields, making it difficult to surface actionable hazard patterns before work begins. This project builds an end-to-end pipeline on OSHA accident abstracts to:
1. **Extract structured safety fields** (`cause`, `activity`, `equipment`, `missing_control`) into an 8-class taxonomy with strict schema validation.
2. **Quantify hazard exposure and reporting bias** across causes, activities, equipment, and failed controls.
3. **Deliver a zero-hallucination pre-task warning CLI** powered by Retrieval-Augmented Generation (RAG) that cites only matched historical `summary_nr` cases and refuses to guess when no close historical match exists.

---

## How to Run (Under 5 Commands)
```bash
pip install -r requirements.txt
python src/04_risk_analysis.py
python src/05_rag_warning_tool.py --eval-20
python src/06_evaluate_models.py
```

### Pipeline Scripts Reference
- [01_prepare_data.py](file:///c:/Users/dhani/Documents/osha-safety-warning/src/01_prepare_data.py): Splits `4,847` non-empty OSHA abstracts into `150` blind test rows (`data/test_150_blind.csv`), `150` full ground-truth rows (`data/test_150_ground_truth.csv`), and `4,697` remaining rows (`data/train_remaining.csv`).
- [01b_make_annotation_sheets.py](file:///c:/Users/dhani/Documents/osha-safety-warning/src/01b_make_annotation_sheets.py): Generates blind annotation sheets for Annotator 1 (`150` rows) and Annotator 2 (`50`-row overlap) aligned with [labelling_guide.md](file:///c:/Users/dhani/Documents/osha-safety-warning/labelling_guide.md).
- [02_baseline_tfidf.py](file:///c:/Users/dhani/Documents/osha-safety-warning/src/02_baseline_tfidf.py): Weakly supervised `TfidfVectorizer(ngram_range=(1, 2), max_features=5000)` + `LogisticRegression(class_weight="balanced")` baseline.
- [03_llm_extraction_colab.py](file:///c:/Users/dhani/Documents/osha-safety-warning/src/03_llm_extraction_colab.py): Standalone 4-bit `Qwen2.5-7B-Instruct` extraction script with 4 few-shot examples, Pydantic validation, and 200-row checkpointing for Google Colab T4 GPU.
- [04_risk_analysis.py](file:///c:/Users/dhani/Documents/osha-safety-warning/src/04_risk_analysis.py): Produces risk tables (including `(activity, cause)` death and hospitalization rates saved to [activity_cause_risks.csv](file:///c:/Users/dhani/Documents/osha-safety-warning/outputs/activity_cause_risks.csv)) and dark/pastel-pink charts in `outputs/charts/` (`cause_distribution.png`, `severity_by_cause.png`, `top_equipment_risks.png`, `activity_cause_risks.png`).
- [05_rag_warning_tool.py](file:///c:/Users/dhani/Documents/osha-safety-warning/src/05_rag_warning_tool.py): Builds/loads the persistent ChromaDB vector index (`data/chroma_db`) and outputs cited pre-task safety warnings (`--query`, `--eval-20`, `--samples`, or interactive mode). `--eval-20` saves results with explicit per-query `relevance_judgment` (`Relevant` / `Partially Relevant` / `Low Confidence / Refused`) and `notes` columns to [rag_20_queries_eval.csv](file:///c:/Users/dhani/Documents/osha-safety-warning/outputs/rag_20_queries_eval.csv).
- [06_evaluate_models.py](file:///c:/Users/dhani/Documents/osha-safety-warning/src/06_evaluate_models.py): Evaluates inter-annotator agreement (`n=50`), model performance (`n=150`), and consistency against OSHA's original `Event type` and `Nature of Injury` codes.

---

## Data & Tools Used
- **Dataset:** Kaggle OSHA Accident and Injury dataset (`data/raw/OSHA HSE DATA_ALL ABSTRACTS 15-17_FINAL.csv`, `4,847` valid abstracts after dropping null/empty `Abstract Text`).
- **Models & Embeddings:**
  - `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (`transformers` + `bitsandbytes`, run on Google Colab T4 GPU) for structured JSON extraction.
  - `TfidfVectorizer` + `LogisticRegression` (`scikit-learn`) with regex weak supervision as the lightweight baseline.
  - `sentence-transformers/all-MiniLM-L6-v2` + `ChromaDB` (`PersistentClient`, cosine space) for historical case retrieval.
- **Validation & Visualization:** `pydantic`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `tqdm`.
- **AI Coding Assistants:** Antigravity IDE / Gemini used for scaffolding scripts, annotation consistency checks, chart styling, and evaluation harnesses.

---

## Key Assumptions & Section 5: Multilingual Adaptation Design

### Key Assumptions
1. **8-Class Cause Taxonomy:** All incidents are mapped to one primary proximate `cause` (`Fall from height`, `Struck-by object/equipment`, `Caught-in or -between`, `Electrocution / electrical contact`, `Collapse / cave-in`, `Slip / trip / same-level fall`, `Thermal / chemical / fire`, `Other`) using ordered tie-breaking rules in [labelling_guide.md](file:///c:/Users/dhani/Documents/osha-safety-warning/labelling_guide.md).
2. **Zero-Hallucination Similarity Gate (`0.65`):** The RAG tool enforces a cosine distance threshold of `0.65` (cosine similarity $\ge 0.35$) with `top_k=3`. Queries exceeding `0.65` return an explicit *no close historical match* refusal instead of fabricating controls.
3. **Severity Reporting Bias:** `61.2%` of records in `data/train_extracted.csv` (`2,872 / 4,691`) are `Fatal`. OSHA investigation abstracts under-represent minor injuries and near-misses, so counts reflect investigated severe incidents rather than true site exposure rates.

### Section 5: Adapting to English / Hindi / Marathi Near-Misses (Low-Data Regime)
When deploying this system on an Indian construction site with only a few hundred English, Hindi (Devanagari/Romanized Hinglish), and Marathi near-miss logs:
1. **Multilingual Embeddings (`BAAI/bge-m3`):** Replace `all-MiniLM-L6-v2` with `BAAI/bge-m3` (supporting 100+ languages including English, Hindi, and Marathi) to embed site logs and OSHA abstracts into a single cross-lingual vector space.
2. **Hybrid Search Seeded with OSHA Data:** Seed ChromaDB with the `4,680` OSHA cases as the high-severity backbone, then index local near-misses using hybrid retrieval (dense `BGE-M3` vectors + sparse lexical/BM25 matching for domain keywords like *shuttering*, *jhoola*, *sariya*, *trench*, *LOTO*) and boost local site matches via metadata weighting.
3. **Code-Mixed Few-Shot Extraction (`Qwen2.5-7B-Instruct`):** Keep the exact 8-class English JSON output schema (so downstream analytics stay unified) while adding 4–6 code-mixed Hinglish/Marathi near-miss examples to the system prompt (e.g., *"slab shuttering kholte waqt harness nahi lagaya tha"* -> `cause: "Fall from height"`, `missing_control: "fall arrest / guardrail"`).
4. **Human-in-the-Loop Calibration:** Annotate a 50-record multilingual validation slice using the existing tie-breaking guide to recalibrate the cosine distance threshold for `BGE-M3` before production rollout.
