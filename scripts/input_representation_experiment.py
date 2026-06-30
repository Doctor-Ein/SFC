from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from sfc_commentary.data import linearize_structured_input, read_jsonl
from sfc_commentary.infer import generate_commentary


ROOT = Path(__file__).resolve().parents[1]
BASE_TRAIN = ROOT / "data" / "sample" / "train.jsonl"
BASE_VALID = ROOT / "data" / "sample" / "valid.jsonl"
EXP_DIR = ROOT / "exp" / "input_representation_3_1"
DATASET_DIR = EXP_DIR / "datasets"
RESULTS_DIR = EXP_DIR / "results"
MODELS_DIR = EXP_DIR / "models"

GROUPS = ("A", "B", "C", "D")
GROUP_DESCRIPTIONS = {
    "A": "Named stable structured text",
    "B": "Stable value-only sequence without field names",
    "C": "Named fields with deterministic shuffled order",
    "D": "Compact raw-feature style encoding",
}


def _players(structured_input: dict[str, Any]) -> list[dict[str, Any]]:
    return list(structured_input.get("surrounding_players", []))


def _player_value(player: dict[str, Any]) -> str:
    return " ".join(
        [
            str(player.get("name", "unknown")),
            str(player.get("side", "unknown")),
            str(player.get("relative_position", "unknown")),
            str(player.get("movement_direction", "unknown")),
        ]
    )


def source_a(structured_input: dict[str, Any], _: str) -> str:
    return linearize_structured_input(structured_input)


def source_b(structured_input: dict[str, Any], _: str) -> str:
    values = [
        str(structured_input.get("subject", "")),
        str(structured_input.get("ball_status", "")),
        str(structured_input.get("clock", "")),
        str(structured_input.get("ball_control_state", "")),
        str(structured_input.get("nearby_opponent_count", "")),
        str(structured_input.get("nearby_teammate_count", "")),
    ]
    values.extend(_player_value(player) for player in _players(structured_input))
    return "Generate football commentary from these ordered values: " + " ; ".join(values)


def source_c(structured_input: dict[str, Any], event_id: str) -> str:
    fields = [
        f"subject={structured_input.get('subject', '')}",
        f"ball_status={structured_input.get('ball_status', '')}",
        f"clock={structured_input.get('clock', '')}",
        f"ball_control_state={structured_input.get('ball_control_state', '')}",
        f"nearby_opponent_count={structured_input.get('nearby_opponent_count', '')}",
        f"nearby_teammate_count={structured_input.get('nearby_teammate_count', '')}",
    ]
    fields.extend(
        (
            f"player_{index}: name={player.get('name', 'unknown')}, side={player.get('side', 'unknown')}, "
            f"relative_position={player.get('relative_position', 'unknown')}, "
            f"movement_direction={player.get('movement_direction', 'unknown')}"
        )
        for index, player in enumerate(_players(structured_input), start=1)
    )
    seed = sum(ord(char) for char in event_id)
    ordered = sorted(fields, key=lambda item: ((sum(ord(char) for char in item) + seed) % 17, item))
    return "Generate vivid English football commentary for this shuffled structured play: " + "; ".join(ordered)


def source_d(structured_input: dict[str, Any], _: str) -> str:
    players = [
        "|".join(
            [
                f"n:{player.get('name', 'unknown')}",
                f"s:{player.get('side', 'unknown')}",
                f"p:{player.get('relative_position', 'unknown')}",
                f"m:{player.get('movement_direction', 'unknown')}",
            ]
        )
        for player in _players(structured_input)
    ]
    base = [
        f"S:{structured_input.get('subject', '')}",
        f"B:{structured_input.get('ball_status', '')}",
        f"T:{structured_input.get('clock', '')}",
        f"C:{structured_input.get('ball_control_state', '')}",
        f"O:{structured_input.get('nearby_opponent_count', '')}",
        f"M:{structured_input.get('nearby_teammate_count', '')}",
    ]
    return "GEN_FOOTBALL_COMMENTARY " + " ".join(base + [f"P{idx}:{player}" for idx, player in enumerate(players, 1)])


SOURCE_BUILDERS = {
    "A": source_a,
    "B": source_b,
    "C": source_c,
    "D": source_d,
}


def _convert_record(record: dict[str, Any], group: str) -> dict[str, Any]:
    event_id = str(record.get("event_id", "unknown"))
    structured_input = record["structured_input"]
    converted = dict(record)
    converted["source_text"] = SOURCE_BUILDERS[group](structured_input, event_id)
    converted["representation_group"] = group
    converted["representation_description"] = GROUP_DESCRIPTIONS[group]
    return converted


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def prepare_datasets() -> None:
    train_records = read_jsonl(BASE_TRAIN)
    valid_records = read_jsonl(BASE_VALID)
    for group in GROUPS:
        _write_jsonl(DATASET_DIR / group / "train.jsonl", [_convert_record(record, group) for record in train_records])
        _write_jsonl(DATASET_DIR / group / "valid.jsonl", [_convert_record(record, group) for record in valid_records])
    manifest = {
        "experiment": "3.1 input representation contrast",
        "groups": GROUP_DESCRIPTIONS,
        "base_train": str(BASE_TRAIN),
        "base_valid": str(BASE_VALID),
        "train_records": len(train_records),
        "valid_records": len(valid_records),
    }
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def _ngram_counts(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index : index + n]) for index in range(max(0, len(tokens) - n + 1)))


def sentence_bleu(reference: str, candidate: str, max_n: int = 4) -> float:
    ref_tokens = _tokens(reference)
    cand_tokens = _tokens(candidate)
    if not cand_tokens:
        return 0.0
    precisions: list[float] = []
    for n in range(1, max_n + 1):
        ref_counts = _ngram_counts(ref_tokens, n)
        cand_counts = _ngram_counts(cand_tokens, n)
        total = sum(cand_counts.values())
        if total == 0:
            precisions.append(1e-9)
            continue
        overlap = sum(min(count, ref_counts[ngram]) for ngram, count in cand_counts.items())
        precisions.append((overlap + 1.0) / (total + 1.0))
    brevity_penalty = 1.0 if len(cand_tokens) > len(ref_tokens) else math.exp(1.0 - len(ref_tokens) / max(1, len(cand_tokens)))
    return brevity_penalty * math.exp(sum(math.log(value) for value in precisions) / max_n)


def rouge_l(reference: str, candidate: str) -> float:
    ref = _tokens(reference)
    cand = _tokens(candidate)
    if not ref or not cand:
        return 0.0
    dp = [[0] * (len(cand) + 1) for _ in range(len(ref) + 1)]
    for i, ref_token in enumerate(ref, start=1):
        for j, cand_token in enumerate(cand, start=1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if ref_token == cand_token else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[-1][-1]
    precision = lcs / len(cand)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_models(case_count: int = 5) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []

    base_cases = read_jsonl(BASE_VALID)[:case_count]
    for group in GROUPS:
        model_path = MODELS_DIR / group / "merged"
        valid_records = read_jsonl(DATASET_DIR / group / "valid.jsonl")
        bleu_scores: list[float] = []
        rouge_scores: list[float] = []
        exact_matches = 0
        for record in valid_records:
            prediction = generate_commentary(model_path=model_path, payload=record)
            reference = record["target_commentary"]
            bleu = sentence_bleu(reference, prediction)
            rouge = rouge_l(reference, prediction)
            bleu_scores.append(bleu)
            rouge_scores.append(rouge)
            exact_matches += int(prediction.strip() == reference.strip())
            all_rows.append(
                {
                    "group": group,
                    "event_id": record["event_id"],
                    "reference": reference,
                    "prediction": prediction,
                    "bleu": bleu,
                    "rouge_l": rouge,
                }
            )
        metrics_path = MODELS_DIR / group / "eval_metrics.json"
        eval_loss = ""
        if metrics_path.exists():
            eval_loss = json.loads(metrics_path.read_text(encoding="utf-8")).get("eval_loss", "")
        metrics_rows.append(
            {
                "group": group,
                "description": GROUP_DESCRIPTIONS[group],
                "eval_loss": eval_loss,
                "bleu": sum(bleu_scores) / len(bleu_scores),
                "rouge_l": sum(rouge_scores) / len(rouge_scores),
                "exact_match_rate": exact_matches / len(valid_records),
                "valid_count": len(valid_records),
            }
        )

    for case_index, base_record in enumerate(base_cases, start=1):
        row: dict[str, Any] = {
            "case_id": case_index,
            "event_id": base_record["event_id"],
            "state": base_record["structured_input"]["ball_control_state"],
            "reference": base_record["target_commentary"],
        }
        for group in GROUPS:
            record = _convert_record(base_record, group)
            row[f"{group}_source"] = record["source_text"]
            row[f"{group}_prediction"] = generate_commentary(model_path=MODELS_DIR / group / "merged", payload=record)
        comparison_rows.append(row)

    _write_csv(RESULTS_DIR / "metrics_summary.csv", metrics_rows)
    _write_csv(RESULTS_DIR / "valid_predictions.csv", all_rows)
    _write_csv(RESULTS_DIR / "case_comparison_5.csv", comparison_rows)
    (RESULTS_DIR / "case_comparison_5.md").write_text(_comparison_markdown(comparison_rows), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _comparison_markdown(rows: list[dict[str, Any]]) -> str:
    parts = ["# 3.1 Input Representation Case Comparison", ""]
    for row in rows:
        parts.extend(
            [
                f"## Case {row['case_id']}: {row['event_id']}",
                "",
                f"- State: `{row['state']}`",
                f"- Reference: {row['reference']}",
                "",
            ]
        )
        for group in GROUPS:
            parts.extend(
                [
                    f"### Group {group}: {GROUP_DESCRIPTIONS[group]}",
                    "",
                    f"Prediction: {row[f'{group}_prediction']}",
                    "",
                    "Source:",
                    "",
                    "```text",
                    row[f"{group}_source"],
                    "```",
                    "",
                ]
            )
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and evaluate the 3.1 input representation experiment.")
    parser.add_argument("command", choices=["prepare", "evaluate"])
    parser.add_argument("--case-count", type=int, default=5)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare_datasets()
    elif args.command == "evaluate":
        evaluate_models(case_count=args.case_count)


if __name__ == "__main__":
    main()
