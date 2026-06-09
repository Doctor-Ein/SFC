from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from sfc_commentary.data import linearize_structured_input, read_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate football commentary from structured inputs.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-json", help="Path to a JSONL file. Only the first sample is used.")
    parser.add_argument("--inline-json", help="Inline JSON payload containing 'structured_input'.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--num-beams", type=int, default=4)
    return parser.parse_args()


def load_payload(args: argparse.Namespace) -> dict[str, Any]:
    if args.inline_json:
        return json.loads(args.inline_json)
    if args.input_json:
        records = read_jsonl(args.input_json)
        if not records:
            raise ValueError("The provided JSONL file is empty.")
        return records[0]
    raise ValueError("Provide either --input-json or --inline-json.")


@lru_cache(maxsize=2)
def _load_model_bundle(model_path: str) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    return tokenizer, model


def generate_commentary(
    model_path: str | Path,
    payload: dict[str, Any],
    max_new_tokens: int = 64,
    num_beams: int = 4,
) -> str:
    tokenizer, model = _load_model_bundle(str(model_path))
    structured_input = payload["structured_input"]
    source_text = payload.get("source_text") or linearize_structured_input(structured_input)
    inputs = tokenizer(source_text, return_tensors="pt", truncation=True)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        early_stopping=True,
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()


def main() -> None:
    args = parse_args()
    payload = load_payload(args)
    print(
        generate_commentary(
            model_path=args.model_path,
            payload=payload,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
        )
    )


if __name__ == "__main__":
    main()
