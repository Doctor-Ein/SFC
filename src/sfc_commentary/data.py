from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict

TASK_PREFIX = "Generate vivid English football commentary for this structured play:"


def _join_items(items: list[str]) -> str:
    return "; ".join(item for item in items if item)


def _stringify_touch_event(touch_event: Any) -> str:
    if isinstance(touch_event, dict):
        player = touch_event.get("player", "unknown")
        return f"touch_player={player}"
    if touch_event:
        return f"touch_player={touch_event}"
    return "touch_player=none"


def _stringify_surrounding_players(players: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for index, player in enumerate(players, start=1):
        name = player.get("name", "unknown")
        side = player.get("side", "unknown")
        relative_position = player.get("relative_position", "unknown")
        movement_direction = player.get("movement_direction", "unknown")
        chunks.append(
            (
                f"player_{index}: name={name}, side={side}, "
                f"relative_position={relative_position}, movement_direction={movement_direction}"
            )
        )
    return _join_items(chunks)


def linearize_structured_input(structured_input: dict[str, Any]) -> str:
    """Convert a low-semantic football state slice into a stable text prompt for BART."""
    subject = structured_input.get("subject", "Unknown subject")
    ball_status = structured_input.get("ball_status", "unknown")
    ball_owner = structured_input.get("ball_owner", "none")
    time_id = structured_input.get("time_id", "unknown")
    clock = structured_input.get("clock", "unknown")
    touch_event = structured_input.get("touch_event")
    nearby_opponent_count = structured_input.get("nearby_opponent_count", 0)
    nearby_teammate_count = structured_input.get("nearby_teammate_count", 0)
    surrounding_players = structured_input.get("surrounding_players", [])

    fields = [
        f"subject={subject}",
        f"ball_status={ball_status}",
        f"ball_owner={ball_owner}",
        f"time_id={time_id}",
        f"clock={clock}",
        _stringify_touch_event(touch_event),
        f"nearby_opponent_count={nearby_opponent_count}",
        f"nearby_teammate_count={nearby_teammate_count}",
    ]
    if surrounding_players:
        fields.append(_stringify_surrounding_players(surrounding_players))

    return f"{TASK_PREFIX} {_join_items(fields)}"


def normalize_record(record: dict[str, Any]) -> dict[str, str]:
    if "structured_input" not in record:
        raise ValueError("Each record must include 'structured_input'.")

    source_text = record.get("source_text") or linearize_structured_input(record["structured_input"])
    target_text = record.get("target_commentary") or record.get("commentary") or ""
    if not target_text:
        raise ValueError("Each record must include 'target_commentary' or 'commentary'.")

    return {
        "event_id": str(record.get("event_id", "unknown-event")),
        "source_text": source_text,
        "target_text": target_text,
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def load_dataset_dict(train_file: str | Path, valid_file: str | Path) -> DatasetDict:
    train_records = [normalize_record(record) for record in read_jsonl(train_file)]
    valid_records = [normalize_record(record) for record in read_jsonl(valid_file)]
    return DatasetDict(
        {
            "train": Dataset.from_list(train_records),
            "validation": Dataset.from_list(valid_records),
        }
    )


def preprocess_function(
    batch: dict[str, list[str]],
    tokenizer,
    max_source_length: int,
    max_target_length: int,
) -> dict[str, Any]:
    model_inputs = tokenizer(
        batch["source_text"],
        max_length=max_source_length,
        truncation=True,
        padding=False,
    )
    labels = tokenizer(
        text_target=batch["target_text"],
        max_length=max_target_length,
        truncation=True,
        padding=False,
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs
