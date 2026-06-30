from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "sample"
TRAIN_PATH = DATA_DIR / "train.jsonl"
VALID_PATH = DATA_DIR / "valid.jsonl"
TRAIN_BACKUP_PATH = DATA_DIR / "train_legacy.jsonl"
VALID_BACKUP_PATH = DATA_DIR / "valid_legacy.jsonl"

HOLDERS = [
    "Messi",
    "Saka",
    "Vinicius",
    "Salah",
    "Rodrygo",
    "Musiala",
    "Palmer",
    "Yamal",
    "Mbappe",
    "Leao",
    "Foden",
    "Martinelli",
]

RUNNERS = [
    "Dani Alves",
    "Alba",
    "Odegaard",
    "Bellingham",
    "De Bruyne",
    "Maddison",
    "Pedri",
    "Kane",
    "Diaz",
    "Havertz",
    "Bruno Fernandes",
    "Pulisic",
    "Olise",
]

DEFENDERS = [
    "Van Dijk",
    "Kounde",
    "Dias",
    "Saliba",
    "Tomori",
    "White",
    "Walker",
    "Araujo",
    "Rice",
    "Stones",
    "Martinez",
    "Bastoni",
]

DEFENDER_POSITIONS = ["front-left", "front-right", "inside-left", "inside-right", "front-center"]
OVERLAP_STAGES = ["isolate_defender", "wait_runner", "release_pass", "carry_lane"]
UNDERLAP_STAGES = ["isolate_defender", "wait_runner", "release_pass", "carry_inside"]


@dataclass(frozen=True)
class SampleContext:
    index: int
    holder: str
    runner: str
    defender: str
    side: str
    opposite_side: str
    inside: str
    outside: str
    defender_position: str


def _backup_if_needed() -> None:
    if TRAIN_PATH.exists() and not TRAIN_BACKUP_PATH.exists():
        shutil.copyfile(TRAIN_PATH, TRAIN_BACKUP_PATH)
    if VALID_PATH.exists() and not VALID_BACKUP_PATH.exists():
        shutil.copyfile(VALID_PATH, VALID_BACKUP_PATH)


def _clock_from_index(index: int) -> str:
    return f"{10 + index}'"


def _ctx(index: int) -> SampleContext:
    side = "left" if index % 2 == 0 else "right"
    holder = HOLDERS[index % len(HOLDERS)]
    runner = RUNNERS[(index * 3) % len(RUNNERS)]
    defender = DEFENDERS[(index + 5) % len(DEFENDERS)]
    if index <= 12:
        side = "left"
        holder = "Messi"
        runner = "Dani Alves"
        defender = "Van Dijk"
    opposite_side = "right" if side == "left" else "left"
    return SampleContext(
        index=index,
        holder=holder,
        runner=runner,
        defender=defender,
        side=side,
        opposite_side=opposite_side,
        inside=f"inside-{side}",
        outside=f"outside-{side}",
        defender_position=DEFENDER_POSITIONS[index % len(DEFENDER_POSITIONS)],
    )


def _record(
    *,
    event_id: str,
    ctx: SampleContext,
    subject: str,
    ball_control_state: str,
    self_position: str,
    self_direction: str,
    teammate: str,
    teammate_position: str,
    teammate_direction: str,
    defender_position: str,
    defender_direction: str,
    target_commentary: str,
) -> dict[str, object]:
    return {
        "match_id": "curated-overlap-underlap-stages",
        "event_id": event_id,
        "structured_input": {
            "subject": subject,
            "ball_status": "ground",
            "clock": _clock_from_index(ctx.index),
            "ball_control_state": ball_control_state,
            "nearby_opponent_count": 1,
            "nearby_teammate_count": 1,
            "surrounding_players": [
                {
                    "name": subject,
                    "side": "self",
                    "relative_position": self_position,
                    "movement_direction": self_direction,
                },
                {
                    "name": ctx.defender,
                    "side": "opponent",
                    "relative_position": defender_position,
                    "movement_direction": defender_direction,
                },
                {
                    "name": teammate,
                    "side": "teammate",
                    "relative_position": teammate_position,
                    "movement_direction": teammate_direction,
                },
            ],
        },
        "target_commentary": target_commentary,
    }


def build_overlap_record(ctx: SampleContext, variant: int) -> dict[str, object]:
    stage = OVERLAP_STAGES[variant % len(OVERLAP_STAGES)]
    if stage == "isolate_defender":
        return _record(
            event_id=f"overlap-isolate-defender-{ctx.index:03d}",
            ctx=ctx,
            subject=ctx.holder,
            ball_control_state="overlap_isolate_defender",
            self_position="center",
            self_direction=f"forward-{ctx.side}",
            teammate=ctx.runner,
            teammate_position=ctx.outside,
            teammate_direction=f"forward-{ctx.side}",
            defender_position=ctx.defender_position,
            defender_direction=f"side-{ctx.side}",
            target_commentary=f"{ctx.holder} faces {ctx.defender} on the {ctx.side} side.",
        )
    if stage == "wait_runner":
        return _record(
            event_id=f"overlap-wait-runner-{ctx.index:03d}",
            ctx=ctx,
            subject=ctx.holder,
            ball_control_state="overlap_wait_runner",
            self_position="center",
            self_direction="hold",
            teammate=ctx.runner,
            teammate_position=ctx.outside,
            teammate_direction=f"forward-{ctx.side}",
            defender_position=ctx.defender_position,
            defender_direction=f"side-{ctx.side}",
            target_commentary=f"{ctx.holder} slows down and waits for {ctx.runner} outside him.",
        )
    if stage == "release_pass":
        return _record(
            event_id=f"overlap-release-pass-{ctx.index:03d}",
            ctx=ctx,
            subject=ctx.holder,
            ball_control_state="overlap_release_pass",
            self_position="center",
            self_direction=f"inside-{ctx.side}",
            teammate=ctx.runner,
            teammate_position=ctx.outside,
            teammate_direction=f"forward-{ctx.side}",
            defender_position=ctx.defender_position,
            defender_direction=f"inside-{ctx.opposite_side}",
            target_commentary=f"{ctx.holder} releases the pass into {ctx.runner}'s overlap.",
        )
    return _record(
        event_id=f"overlap-carry-lane-{ctx.index:03d}",
        ctx=ctx,
        subject=ctx.runner,
        ball_control_state="overlap_carry_lane",
        self_position=ctx.outside,
        self_direction=f"forward-{ctx.side}",
        teammate=ctx.holder,
        teammate_position=f"inside-{ctx.opposite_side}",
        teammate_direction="hold",
        defender_position=f"inside-{ctx.opposite_side}",
        defender_direction="backward",
        target_commentary=(
            f"{ctx.runner} carries down the outside, and {ctx.holder}'s delay has created the whole move."
        ),
    )


def build_underlap_record(ctx: SampleContext, variant: int) -> dict[str, object]:
    stage = UNDERLAP_STAGES[variant % len(UNDERLAP_STAGES)]
    if stage == "isolate_defender":
        return _record(
            event_id=f"underlap-isolate-defender-{ctx.index:03d}",
            ctx=ctx,
            subject=ctx.holder,
            ball_control_state="underlap_isolate_defender",
            self_position="center",
            self_direction=f"forward-{ctx.side}",
            teammate=ctx.runner,
            teammate_position=ctx.inside,
            teammate_direction=f"forward-{ctx.opposite_side}",
            defender_position=ctx.defender_position,
            defender_direction=f"side-{ctx.side}",
            target_commentary=f"{ctx.holder} faces {ctx.defender} on the {ctx.side} side.",
        )
    if stage == "wait_runner":
        return _record(
            event_id=f"underlap-wait-runner-{ctx.index:03d}",
            ctx=ctx,
            subject=ctx.holder,
            ball_control_state="underlap_wait_runner",
            self_position="center",
            self_direction="hold",
            teammate=ctx.runner,
            teammate_position=ctx.inside,
            teammate_direction=f"forward-{ctx.opposite_side}",
            defender_position=ctx.defender_position,
            defender_direction=f"outside-{ctx.side}",
            target_commentary=f"{ctx.holder} slows down and waits for {ctx.runner} underneath.",
        )
    if stage == "release_pass":
        return _record(
            event_id=f"underlap-release-pass-{ctx.index:03d}",
            ctx=ctx,
            subject=ctx.holder,
            ball_control_state="underlap_release_pass",
            self_position="center",
            self_direction=f"outside-{ctx.side}",
            teammate=ctx.runner,
            teammate_position=ctx.inside,
            teammate_direction=f"forward-{ctx.opposite_side}",
            defender_position=ctx.defender_position,
            defender_direction=f"outside-{ctx.side}",
            target_commentary=f"{ctx.holder} slips the pass into {ctx.runner}'s underlap.",
        )
    return _record(
        event_id=f"underlap-carry-inside-{ctx.index:03d}",
        ctx=ctx,
        subject=ctx.runner,
        ball_control_state="underlap_carry_inside",
        self_position=ctx.inside,
        self_direction=f"forward-{ctx.opposite_side}",
        teammate=ctx.holder,
        teammate_position=f"outside-{ctx.opposite_side}",
        teammate_direction="hold",
        defender_position=f"outside-{ctx.opposite_side}",
        defender_direction="backward",
        target_commentary=(
            f"{ctx.runner} carries through the inside channel, and {ctx.holder}'s delay has opened the move."
        ),
    )


def build_records() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for offset in range(50):
        records.append(build_overlap_record(_ctx(offset + 1), offset))
    for offset in range(50):
        records.append(build_underlap_record(_ctx(offset + 51), offset))
    return records


def split_train_valid(records: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    train_records: list[dict[str, object]] = []
    valid_records: list[dict[str, object]] = []
    family_offsets: dict[str, int] = {}
    for record in records:
        structured_input = record.get("structured_input", {})
        if not isinstance(structured_input, dict):
            raise ValueError("Record structured_input must be a dictionary.")
        state = str(structured_input.get("ball_control_state", "unknown"))
        family = "overlap" if state.startswith("overlap_") else "underlap"
        family_index = family_offsets.get(family, 0)
        family_offsets[family] = family_index + 1
        if family_index in {16, 17, 18, 19, 33, 34}:
            valid_records.append(record)
        else:
            train_records.append(record)
    return train_records, valid_records


def _write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")


def main() -> None:
    _backup_if_needed()
    records = build_records()
    train_records, valid_records = split_train_valid(records)
    _write_jsonl(TRAIN_PATH, train_records)
    _write_jsonl(VALID_PATH, valid_records)
    print(f"train_records={len(train_records)}")
    print(f"valid_records={len(valid_records)}")
    print(f"total_records={len(records)}")


if __name__ == "__main__":
    main()
