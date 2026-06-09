from __future__ import annotations

import argparse
import html
import json
import re
import time
from pathlib import Path
from typing import Any

import gradio as gr

from sfc_commentary.infer import generate_commentary

PITCH_WIDTH = 100
PITCH_HEIGHT = 60
TEAM_COLORS = {
    "Blue": "#1d4ed8",
    "Red": "#dc2626",
    "Neutral": "#111827",
}
COMMENTATOR_PREFIX = "The commentator says:"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch a small football commentary demo.")
    parser.add_argument("--scenes-file", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    return parser.parse_args()


def load_scenes(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def format_commentator_say(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith(COMMENTATOR_PREFIX):
        return cleaned
    return f'{COMMENTATOR_PREFIX} "{cleaned}"'


def extract_subtitle_text(commentator_say: str) -> str:
    match = re.search(r'"(.*)"', commentator_say)
    if match:
        return match.group(1).strip()
    return commentator_say.replace(COMMENTATOR_PREFIX, "").strip().strip('"')


def render_pitch(frame: dict[str, Any], scene_title: str) -> str:
    visualization = frame.get("visualization", {})
    players = visualization.get("players", [])
    ball = visualization.get("ball", {})
    subject = frame.get("structured_input", {}).get("subject", "Unknown")
    clock = frame.get("structured_input", {}).get("clock", "")
    time_id = frame.get("structured_input", {}).get("time_id", "")
    time_label = clock or f"slice {time_id}"

    player_svg = []
    for player in players:
        color = TEAM_COLORS.get(player.get("team", "Neutral"), TEAM_COLORS["Neutral"])
        stroke = "#f59e0b" if player.get("name") == subject else "white"
        player_svg.append(
            f'<g>'
            f'<circle cx="{player["x"]}" cy="{player["y"]}" r="2.4" fill="{color}" stroke="{stroke}" stroke-width="0.4"></circle>'
            f'<text x="{player["x"]}" y="{player["y"] - 3.4}" text-anchor="middle" font-size="2.8" fill="#f9fafb">{html.escape(player["name"])}</text>'
            f"</g>"
        )

    ball_x = ball.get("x", 50)
    ball_y = ball.get("y", 30)
    ball_owner = html.escape(ball.get("owner", "Ball"))

    return f"""
    <div style="font-family: Arial, sans-serif; color: #e5e7eb; background: #0f172a; padding: 12px; border-radius: 12px;">
      <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
        <strong>{html.escape(scene_title)}</strong>
        <span>{html.escape(str(time_label))}</span>
      </div>
      <svg viewBox="0 0 {PITCH_WIDTH} {PITCH_HEIGHT}" style="width:100%; height:auto; background:#166534; border-radius:10px;">
        <rect x="1" y="1" width="98" height="58" fill="none" stroke="#d1fae5" stroke-width="0.5"></rect>
        <line x1="50" y1="1" x2="50" y2="59" stroke="#d1fae5" stroke-width="0.5"></line>
        <circle cx="50" cy="30" r="8" fill="none" stroke="#d1fae5" stroke-width="0.5"></circle>
        <rect x="1" y="18" width="15" height="24" fill="none" stroke="#d1fae5" stroke-width="0.5"></rect>
        <rect x="84" y="18" width="15" height="24" fill="none" stroke="#d1fae5" stroke-width="0.5"></rect>
        {''.join(player_svg)}
        <circle cx="{ball_x}" cy="{ball_y}" r="1.2" fill="#fde68a" stroke="#111827" stroke-width="0.3"></circle>
      </svg>
      <div style="margin-top:8px; font-size:13px; color:#cbd5e1;">Ball owner: {ball_owner}</div>
    </div>
    """


def playback_scene(scene: dict[str, Any], model_path: str | None):
    subtitles: list[str] = []
    for frame in scene.get("frames", []):
        if model_path:
            commentator_say = format_commentator_say(generate_commentary(model_path=model_path, payload=frame))
        else:
            fallback = frame.get("commentator_say") or frame.get("reference_commentary", "")
            commentator_say = format_commentator_say(fallback)
        subtitles.append(extract_subtitle_text(commentator_say))
        yield render_pitch(frame, scene.get("title", scene.get("scene_id", "Scene"))), "\n".join(subtitles)
        time.sleep(1.0)


def build_app(scenes: list[dict[str, Any]], model_path: str | None) -> gr.Blocks:
    scene_map = {scene["scene_id"]: scene for scene in scenes}
    default_scene_id = scenes[0]["scene_id"]

    def run_scene(selected_scene_id: str):
        yield from playback_scene(scene_map[selected_scene_id], model_path)

    with gr.Blocks(title="Structured Football Commentary Demo") as app:
        gr.Markdown("# Structured Football Commentary Demo")
        gr.Markdown("选择一个片段后播放，字幕会随着关键帧逐步累积。")
        with gr.Row():
            scene_id = gr.Dropdown(choices=list(scene_map.keys()), value=default_scene_id, label="Scene")
            play_button = gr.Button("Play")
        pitch_html = gr.HTML(render_pitch(scene_map[default_scene_id]["frames"][0], scene_map[default_scene_id]["title"]))
        subtitles = gr.Textbox(label="Generated Commentary", lines=8)

        play_button.click(
            fn=run_scene,
            inputs=[scene_id],
            outputs=[pitch_html, subtitles],
        )

    return app


def main() -> None:
    args = parse_args()
    scenes = load_scenes(args.scenes_file)
    app = build_app(scenes, args.model_path)
    app.launch(server_name=args.server_name, server_port=args.server_port)


if __name__ == "__main__":
    main()
