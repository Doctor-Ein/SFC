from sfc_commentary.data import TASK_PREFIX, linearize_structured_input, normalize_record


def test_linearize_structured_input_contains_core_fields():
    structured = {
        "subject": "Messi",
        "ball_status": "ground",
        "ball_owner": "Messi",
        "time_id": 12,
        "clock": "12'",
        "touch_event": {"player": "Messi"},
        "nearby_opponent_count": 2,
        "nearby_teammate_count": 1,
        "surrounding_players": [
            {
                "name": "Messi",
                "side": "self",
                "relative_position": "center",
                "movement_direction": "forward-left",
            },
            {
                "name": "Van Dijk",
                "side": "opponent",
                "relative_position": "front-left",
                "movement_direction": "backward",
            }
        ],
    }

    text = linearize_structured_input(structured)

    assert text.startswith(TASK_PREFIX)
    assert "subject=Messi" in text
    assert "ball_status=ground" in text
    assert "touch_player=Messi" in text
    assert "player_2: name=Van Dijk" in text


def test_normalize_record_uses_target_commentary():
    record = {
        "event_id": "demo-1",
        "structured_input": {
            "subject": "Messi",
            "ball_status": "ground",
            "ball_owner": "Messi",
            "time_id": 12,
            "clock": "12'",
            "touch_event": {"player": "Messi"},
            "nearby_opponent_count": 2,
            "nearby_teammate_count": 1,
            "surrounding_players": [],
        },
        "target_commentary": "Messi drifts inside.",
    }

    normalized = normalize_record(record)

    assert normalized["event_id"] == "demo-1"
    assert normalized["target_text"] == "Messi drifts inside."
