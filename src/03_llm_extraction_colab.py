"""
Standalone LLM extraction script for Google Colab (T4 16GB GPU).

Colab setup:
    pip install -q transformers accelerate bitsandbytes pydantic pandas tqdm

Usage:
    python src/03_llm_extraction_colab.py --data-dir data
    python src/03_llm_extraction_colab.py --data-dir data --only-test
    python src/03_llm_extraction_colab.py --data-dir data --only-train --batch-size 4
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Literal

import bitsandbytes  # noqa: F401  # Ensure bitsandbytes is available for 4-bit loading
import pandas as pd
import torch
from pydantic import BaseModel, Field, field_validator
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
CHECKPOINT_EVERY = 200

CAUSE_OPTIONS = (
    "Fall from height",
    "Struck-by object/equipment",
    "Caught-in or -between",
    "Electrocution / electrical contact",
    "Collapse / cave-in",
    "Slip / trip / same-level fall",
    "Thermal / chemical / fire",
    "Other",
)

CauseCategory = Literal[
    "Fall from height",
    "Struck-by object/equipment",
    "Caught-in or -between",
    "Electrocution / electrical contact",
    "Collapse / cave-in",
    "Slip / trip / same-level fall",
    "Thermal / chemical / fire",
    "Other",
]

CAUSE_NORMALIZATION = {opt.lower(): opt for opt in CAUSE_OPTIONS}
CAUSE_KEYWORDS_FALLBACK: list[tuple[str, tuple[str, ...]]] = [
    ("Collapse / cave-in", ("collapse", "cave-in", "cave in")),
    ("Electrocution / electrical contact", ("electrocut", "electrical", "shock", "arc flash")),
    ("Thermal / chemical / fire", ("thermal", "chemical", "fire", "burn", "explosion")),
    ("Fall from height", ("fall from height", "fell from", "elevation")),
    ("Caught-in or -between", ("caught", "crush", "pinch", "pinned")),
    ("Struck-by object/equipment", ("struck", "hit by")),
    ("Slip / trip / same-level fall", ("slip", "trip", "same-level", "same level")),
]


def normalize_cause(value: str) -> str:
    """Map model cause output onto the exact 8-category controlled vocabulary."""
    cleaned = str(value).strip().strip("\"'")
    exact = CAUSE_NORMALIZATION.get(cleaned.lower())
    if exact is not None:
        return exact
    lowered = cleaned.lower()
    for target, keywords in CAUSE_KEYWORDS_FALLBACK:
        if any(kw in lowered for kw in keywords):
            return target
    return "Other"


class AccidentExtraction(BaseModel):
    """Structured safety extraction schema aligned with labelling_guide.md."""

    cause: CauseCategory
    activity: str = Field(..., min_length=1)
    equipment: str = Field(..., min_length=1)
    missing_control: str = Field(..., min_length=1)

    @field_validator("cause", mode="before")
    @classmethod
    def _validate_cause(cls, value: object) -> str:
        return normalize_cause("" if value is None else str(value))

    @field_validator("activity", "equipment", "missing_control", mode="before")
    @classmethod
    def _clean_text_field(cls, value: object, info) -> str:
        text = "" if value is None else str(value).strip()
        if not text:
            return "none" if info.field_name == "equipment" else "not stated"
        return text


SYSTEM_PROMPT = """You are an OSHA construction safety analyst.
Extract structured incident information strictly from the provided Abstract Text.
Return ONLY a single valid JSON object with exactly these 4 keys:
- "cause": MUST be strictly one of:
  1. "Fall from height"
  2. "Struck-by object/equipment"
  3. "Caught-in or -between"
  4. "Electrocution / electrical contact"
  5. "Collapse / cave-in"
  6. "Slip / trip / same-level fall"
  7. "Thermal / chemical / fire"
  8. "Other"
- "activity": short standardized lowercase phrase of what the worker was doing (e.g., "roofing", "scaffolding", "trenching/excavation", "crane/rigging", "formwork/shuttering", "electrical work", "welding/cutting", "demolition", "material handling", or "not stated").
- "equipment": primary machine, vehicle, or tool involved in lowercase singular (e.g., "ladder", "scaffold", "mobile crane", "excavator", "forklift", "power saw", "aerial lift", "electrical panel", or "none").
- "missing_control": safety control stated or directly implied as missing/failed (e.g., "fall arrest / guardrail", "trench shoring / sloping", "lockout/tagout (LOTO)", "machine guard", "crane swing barricade", "PPE", or "not stated").

Tie-breaking rules for "cause":
1. Collapse/cave-in of trench, wall, roof, scaffold, or formwork -> "Collapse / cave-in".
2. Energized electrical contact causing shock/burn or a subsequent fall -> "Electrocution / electrical contact".
3. Struck/knocked off elevation by a swinging load/vehicle -> "Struck-by object/equipment"; simple loss of balance at height -> "Fall from height".
4. Pinned/crushed/pulled into moving machinery -> "Caught-in or -between"; sudden impact without pinning -> "Struck-by object/equipment".
5. Fire, blast, steam, or toxic chemical exposure -> "Thermal / chemical / fire".

Output raw JSON only. No markdown, no explanation."""

# 4 few-shot examples taken directly from labelling_guide.md
FEW_SHOT_EXAMPLES: list[tuple[str, dict[str, str]]] = [
    (
        "An employee was installing shingles on a two-story residential roof without a personal fall arrest system. He stepped backward near the eave and fell 22 feet to the ground.",
        {
            "cause": "Fall from height",
            "activity": "roofing",
            "equipment": "none",
            "missing_control": "fall arrest / guardrail",
        },
    ),
    (
        "A laborer was inside a 9-foot-deep utility trench laying pipe when the unshored east wall caved in, burying him up to his chest.",
        {
            "cause": "Collapse / cave-in",
            "activity": "trenching/excavation",
            "equipment": "none",
            "missing_control": "trench shoring / sloping",
        },
    ),
    (
        "A worker was using a table saw with the blade guard removed to rip plywood when his left hand contacted the spinning blade, amputating two fingers.",
        {
            "cause": "Caught-in or -between",
            "activity": "material handling",
            "equipment": "power saw",
            "missing_control": "machine guard",
        },
    ),
    (
        "An electrician was troubleshooting a 480V distribution panel that had not been locked out and suffered severe electrical shock and burns.",
        {
            "cause": "Electrocution / electrical contact",
            "activity": "electrical work",
            "equipment": "electrical panel",
            "missing_control": "lockout/tagout (LOTO)",
        },
    ),
]


def build_messages(abstract_text: str) -> list[dict[str, str]]:
    """Build chat messages with system instructions, 4 few-shot examples, and target abstract."""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_text, example_json in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": f"Abstract Text:\n{example_text}"})
        messages.append({"role": "assistant", "content": json.dumps(example_json)})
    messages.append({"role": "user", "content": f"Abstract Text:\n{abstract_text}"})
    return messages


def _extract_json_block(raw_text: str) -> str:
    """Strip markdown fences and return the outermost JSON object substring if present."""
    cleaned = re.sub(r"```(?:json)?", "", raw_text, flags=re.IGNORECASE).replace("```", "").strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _regex_fallback_dict(raw_text: str) -> dict[str, str]:
    """Extract fields via regex when JSON parsing fails."""
    extracted: dict[str, str] = {}
    for key in ("cause", "activity", "equipment", "missing_control"):
        match = re.search(
            rf'["\']?{key}["\']?\s*:\s*["\']([^"\'\n\r}}]+)["\']?',
            raw_text,
            flags=re.IGNORECASE,
        )
        if match:
            extracted[key] = match.group(1).strip().rstrip(",")
    return {
        "cause": extracted.get("cause", "Other"),
        "activity": extracted.get("activity", "not stated"),
        "equipment": extracted.get("equipment", "none"),
        "missing_control": extracted.get("missing_control", "not stated"),
    }


def parse_extraction_response(raw_text: str) -> tuple[AccidentExtraction, str]:
    """Parse raw model output into AccidentExtraction with repaired/regex fallback."""
    candidate = _extract_json_block(raw_text)

    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            return AccidentExtraction.model_validate(data), "ok"
    except Exception:
        pass

    # Fallback 1: Python literal / trailing-comma cleanup
    try:
        repaired = re.sub(r",\s*}", "}", candidate)
        data = ast.literal_eval(repaired)
        if isinstance(data, dict):
            return AccidentExtraction.model_validate(data), "repaired"
    except Exception:
        pass

    # Fallback 2: Regex field extraction
    fallback_data = _regex_fallback_dict(raw_text)
    return AccidentExtraction.model_validate(fallback_data), "fallback"


def load_model_and_tokenizer(model_id: str = MODEL_ID):
    """Load 4-bit quantized Qwen2.5-7B-Instruct model and left-padded tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(model_id)
    load_kwargs: dict = {
        "device_map": "auto",
        "torch_dtype": torch.float16,
    }
    if not hasattr(config, "quantization_config"):
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_batch(
    model,
    tokenizer,
    abstracts: list[str],
    max_new_tokens: int = 160,
) -> list[str]:
    """Run batched deterministic generation and decode newly generated tokens."""
    prompts = [
        tokenizer.apply_chat_template(
            build_messages(text),
            tokenize=False,
            add_generation_prompt=True,
        )
        for text in abstracts
    ]
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    ).to(model.device)

    input_len = inputs["input_ids"].shape[1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    generated_tokens = outputs[:, input_len:]
    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)


def run_inference(
    input_csv: Path,
    output_csv: Path,
    model,
    tokenizer,
    batch_size: int = 4,
    checkpoint_every: int = CHECKPOINT_EVERY,
) -> None:
    """Run extraction with resume support and periodic checkpoint saves."""
    df = pd.read_csv(input_csv)
    completed_ids: set = set()
    existing_rows: list[dict] = []

    if output_csv.exists():
        prev_df = pd.read_csv(output_csv)
        existing_rows = prev_df.to_dict(orient="records")
        completed_ids = set(prev_df["summary_nr"].tolist())
        print(f"Resuming {output_csv.name}: {len(completed_ids)}/{len(df)} rows already processed.")

    pending_df = df[~df["summary_nr"].isin(completed_ids)].reset_index(drop=True)
    if pending_df.empty:
        print(f"{output_csv.name} is already complete ({len(df)} rows).")
        return

    results = list(existing_rows)
    processed_since_save = 0

    for start in tqdm(range(0, len(pending_df), batch_size), desc=output_csv.name):
        batch = pending_df.iloc[start : start + batch_size]
        abstracts = batch["Abstract Text"].astype(str).tolist()
        raw_outputs = generate_batch(model, tokenizer, abstracts)

        for (_, row), raw_text in zip(batch.iterrows(), raw_outputs):
            parsed, parse_status = parse_extraction_response(raw_text)
            record = row.to_dict()
            record.update(
                {
                    "cause": parsed.cause,
                    "activity": parsed.activity,
                    "equipment": parsed.equipment,
                    "missing_control": parsed.missing_control,
                    "parse_status": parse_status,
                }
            )
            results.append(record)
            processed_since_save += 1

        if processed_since_save >= checkpoint_every:
            pd.DataFrame(results).to_csv(output_csv, index=False)
            processed_since_save = 0

    pd.DataFrame(results).to_csv(output_csv, index=False)
    print(f"Saved {len(results)} rows to {output_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 4-bit Qwen2.5-7B OSHA incident extraction.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing CSVs.")
    parser.add_argument("--model-id", type=str, default=MODEL_ID, help="Hugging Face model ID.")
    parser.add_argument("--batch-size", type=int, default=4, help="Inference batch size for T4 GPU.")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=CHECKPOINT_EVERY,
        help="Save checkpoint every N processed rows.",
    )
    parser.add_argument("--only-test", action="store_true", help="Run only on test_150_blind.csv.")
    parser.add_argument("--only-train", action="store_true", help="Run only on train_remaining.csv.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer = load_model_and_tokenizer(args.model_id)

    run_test = not args.only_train
    run_train = not args.only_test

    if run_test:
        run_inference(
            input_csv=args.data_dir / "test_150_blind.csv",
            output_csv=args.data_dir / "preds_llm_150.csv",
            model=model,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            checkpoint_every=args.checkpoint_every,
        )

    if run_train:
        run_inference(
            input_csv=args.data_dir / "train_remaining.csv",
            output_csv=args.data_dir / "train_extracted.csv",
            model=model,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            checkpoint_every=args.checkpoint_every,
        )


if __name__ == "__main__":
    main()
