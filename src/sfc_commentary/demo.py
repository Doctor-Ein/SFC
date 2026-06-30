from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pygame

from sfc_commentary.infer import generate_commentary

COMMENTATOR_PREFIX = "The commentator says:"
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 620
FPS = 60
PITCH_RECT = pygame.Rect(80, 48, 800, 440)
SUBTITLE_RECT = pygame.Rect(80, 515, 800, 72)
REPLAY_BUTTON_RECT = pygame.Rect(80, 18, 118, 30)
ALL_SUBTITLES_BUTTON_RECT = pygame.Rect(212, 18, 178, 30)
MODAL_RECT = pygame.Rect(150, 105, 660, 390)
CLOSE_BUTTON_RECT = pygame.Rect(758, 118, 34, 28)
TEAM_COLORS = {
    "Blue": (48, 112, 218),
    "Red": (218, 64, 72),
    "Neutral": (220, 220, 220),
}


@dataclass(frozen=True)
class PlayerState:
    number: int
    team: str
    x: float
    y: float


@dataclass(frozen=True)
class BallState:
    x: float
    y: float


@dataclass(frozen=True)
class AnimationFrame:
    duration: float
    players: dict[str, PlayerState]
    ball: BallState
    subtitle: str
    payload: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the minimal tactical-board commentary demo.")
    parser.add_argument("--scenes-file", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--scene-id")
    parser.add_argument("--width", type=int, default=WINDOW_WIDTH)
    parser.add_argument("--height", type=int, default=WINDOW_HEIGHT)
    return parser.parse_args()


def load_scenes(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def extract_subtitle_text(commentator_say: str) -> str:
    match = re.search(r'"(.*)"', commentator_say.strip())
    if match:
        return match.group(1).strip()
    return commentator_say.replace(COMMENTATOR_PREFIX, "").strip().strip('"')


def choose_scene(scenes: list[dict[str, Any]], scene_id: str | None) -> dict[str, Any]:
    if scene_id is None:
        return scenes[0]
    for scene in scenes:
        if scene.get("scene_id") == scene_id:
            return scene
    raise ValueError(f"Scene not found: {scene_id}")


def build_animation_frames(scene: dict[str, Any], model_path: str | None) -> list[AnimationFrame]:
    frames: list[AnimationFrame] = []
    for raw_frame in scene.get("frames", []):
        board = raw_frame["board"]
        subtitle_source = (
            generate_commentary(model_path=model_path, payload=raw_frame)
            if model_path
            else raw_frame.get("commentator_say", "")
        )
        players = {
            player["id"]: PlayerState(
                number=int(player["number"]),
                team=str(player["team"]),
                x=float(player["x"]),
                y=float(player["y"]),
            )
            for player in board.get("players", [])
        }
        ball = BallState(x=float(board["ball"]["x"]), y=float(board["ball"]["y"]))
        frames.append(
            AnimationFrame(
                duration=float(raw_frame.get("duration", 1.4)),
                players=players,
                ball=ball,
                subtitle=extract_subtitle_text(subtitle_source),
                payload=raw_frame,
            )
        )
    if len(frames) < 2:
        raise ValueError("Demo scene must include at least two animation frames.")
    return frames


def pitch_to_screen(x: float, y: float) -> tuple[int, int]:
    return (
        int(PITCH_RECT.left + (x / 100.0) * PITCH_RECT.width),
        int(PITCH_RECT.top + (y / 60.0) * PITCH_RECT.height),
    )


def lerp(start: float, end: float, amount: float) -> float:
    return start + (end - start) * amount


def smoothstep(value: float) -> float:
    clamped = max(0.0, min(1.0, value))
    return clamped * clamped * (3.0 - 2.0 * clamped)


def interpolate_frame(current: AnimationFrame, nxt: AnimationFrame, amount: float) -> tuple[dict[str, PlayerState], BallState]:
    eased = smoothstep(amount)
    player_ids = current.players.keys() & nxt.players.keys()
    players = {
        player_id: PlayerState(
            number=current.players[player_id].number,
            team=current.players[player_id].team,
            x=lerp(current.players[player_id].x, nxt.players[player_id].x, eased),
            y=lerp(current.players[player_id].y, nxt.players[player_id].y, eased),
        )
        for player_id in player_ids
    }
    ball = BallState(
        x=lerp(current.ball.x, nxt.ball.x, eased),
        y=lerp(current.ball.y, nxt.ball.y, eased),
    )
    return players, ball


def wrap_text(text: str, font: pygame.font.Font, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if font.size(candidate)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines[:2]


def draw_pitch(surface: pygame.Surface) -> None:
    surface.fill((24, 26, 28))
    pygame.draw.rect(surface, (34, 116, 72), PITCH_RECT)
    pygame.draw.rect(surface, (236, 236, 236), PITCH_RECT, width=3)
    pygame.draw.line(surface, (236, 236, 236), (PITCH_RECT.centerx, PITCH_RECT.top), (PITCH_RECT.centerx, PITCH_RECT.bottom), width=2)
    pygame.draw.circle(surface, (236, 236, 236), PITCH_RECT.center, 54, width=2)


def draw_players(surface: pygame.Surface, players: dict[str, PlayerState], font: pygame.font.Font) -> None:
    for player in players.values():
        center = pitch_to_screen(player.x, player.y)
        color = TEAM_COLORS.get(player.team, TEAM_COLORS["Neutral"])
        pygame.draw.circle(surface, (18, 18, 18), center, 18)
        pygame.draw.circle(surface, color, center, 16)
        number_text = font.render(str(player.number), True, (255, 255, 255))
        text_rect = number_text.get_rect(center=center)
        surface.blit(number_text, text_rect)


def draw_ball(surface: pygame.Surface, ball: BallState) -> None:
    center = pitch_to_screen(ball.x, ball.y)
    pygame.draw.circle(surface, (245, 245, 245), center, 8)
    pygame.draw.circle(surface, (20, 20, 20), center, 8, width=2)
    for angle in (0, 120, 240):
        radians = math.radians(angle)
        end = (int(center[0] + math.cos(radians) * 7), int(center[1] + math.sin(radians) * 7))
        pygame.draw.line(surface, (20, 20, 20), center, end, width=1)


def draw_subtitle(surface: pygame.Surface, subtitle: str, font: pygame.font.Font) -> None:
    pygame.draw.rect(surface, (12, 12, 12), SUBTITLE_RECT)
    pygame.draw.rect(surface, (80, 80, 80), SUBTITLE_RECT, width=1)
    lines = wrap_text(subtitle, font, SUBTITLE_RECT.width - 36)
    total_height = len(lines) * font.get_linesize()
    start_y = SUBTITLE_RECT.centery - total_height // 2
    for index, line in enumerate(lines):
        text = font.render(line, True, (245, 245, 245))
        rect = text.get_rect(centerx=SUBTITLE_RECT.centerx, y=start_y + index * font.get_linesize())
        surface.blit(text, rect)


def draw_button(surface: pygame.Surface, rect: pygame.Rect, label: str, font: pygame.font.Font, active: bool = True) -> None:
    fill = (230, 230, 230) if active else (42, 42, 42)
    border = (245, 245, 245) if active else (105, 105, 105)
    text_color = (18, 18, 18) if active else (230, 230, 230)
    pygame.draw.rect(surface, fill, rect, border_radius=4)
    pygame.draw.rect(surface, border, rect, width=1, border_radius=4)
    text = font.render(label, True, text_color)
    surface.blit(text, text.get_rect(center=rect.center))


def draw_controls(surface: pygame.Surface, font: pygame.font.Font) -> None:
    draw_button(surface, REPLAY_BUTTON_RECT, "Replay", font)
    draw_button(surface, ALL_SUBTITLES_BUTTON_RECT, "All Subtitles", font)


def draw_subtitle_modal(surface: pygame.Surface, frames: list[AnimationFrame], title_font: pygame.font.Font, body_font: pygame.font.Font) -> None:
    overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 150))
    surface.blit(overlay, (0, 0))
    pygame.draw.rect(surface, (18, 18, 18), MODAL_RECT, border_radius=6)
    pygame.draw.rect(surface, (220, 220, 220), MODAL_RECT, width=1, border_radius=6)
    pygame.draw.rect(surface, (235, 235, 235), CLOSE_BUTTON_RECT, border_radius=4)
    close_text = body_font.render("X", True, (18, 18, 18))
    surface.blit(close_text, close_text.get_rect(center=CLOSE_BUTTON_RECT.center))

    title = title_font.render("Generated Subtitles", True, (245, 245, 245))
    surface.blit(title, (MODAL_RECT.left + 24, MODAL_RECT.top + 20))

    y = MODAL_RECT.top + 70
    for index, frame in enumerate(frames, start=1):
        prefix = body_font.render(f"{index}.", True, (170, 170, 170))
        surface.blit(prefix, (MODAL_RECT.left + 24, y))
        lines = wrap_text(frame.subtitle, body_font, MODAL_RECT.width - 90)
        for line_index, line in enumerate(lines):
            text = body_font.render(line, True, (235, 235, 235))
            surface.blit(text, (MODAL_RECT.left + 58, y + line_index * body_font.get_linesize()))
        y += max(1, len(lines)) * body_font.get_linesize() + 16
        if y > MODAL_RECT.bottom - 34:
            break


def run_demo(scene: dict[str, Any], frames: list[AnimationFrame], width: int, height: int) -> None:
    pygame.init()
    pygame.display.set_caption(scene.get("title", "SFC Tactical Commentary Demo"))
    surface = pygame.display.set_mode((width, height))
    clock = pygame.time.Clock()
    number_font = pygame.font.SysFont("Arial", 20, bold=True)
    subtitle_font = pygame.font.SysFont("Arial", 24)
    button_font = pygame.font.SysFont("Arial", 17, bold=True)
    modal_title_font = pygame.font.SysFont("Arial", 26, bold=True)
    modal_body_font = pygame.font.SysFont("Arial", 19)

    frame_index = 0
    elapsed = 0.0
    playing = True
    show_modal = False
    running = True
    while running:
        delta = clock.tick(FPS) / 1000.0
        if playing and not show_modal:
            elapsed += delta
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                if show_modal:
                    show_modal = False
                else:
                    running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                frame_index = 0
                elapsed = 0.0
                playing = True
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_s:
                show_modal = not show_modal
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if show_modal:
                    if CLOSE_BUTTON_RECT.collidepoint(event.pos) or not MODAL_RECT.collidepoint(event.pos):
                        show_modal = False
                elif REPLAY_BUTTON_RECT.collidepoint(event.pos):
                    frame_index = 0
                    elapsed = 0.0
                    playing = True
                elif ALL_SUBTITLES_BUTTON_RECT.collidepoint(event.pos):
                    show_modal = True

        current = frames[frame_index]
        is_last_frame = frame_index == len(frames) - 1
        next_index = frame_index if is_last_frame else frame_index + 1
        nxt = frames[next_index]
        if playing and elapsed >= current.duration:
            elapsed = 0.0
            if is_last_frame:
                playing = False
            else:
                frame_index = next_index
                current = frames[frame_index]
                is_last_frame = frame_index == len(frames) - 1
                nxt = frames[frame_index if is_last_frame else frame_index + 1]

        players, ball = interpolate_frame(current, nxt, elapsed / max(current.duration, 0.01))
        draw_pitch(surface)
        draw_controls(surface, button_font)
        draw_players(surface, players, number_font)
        draw_ball(surface, ball)
        draw_subtitle(surface, current.subtitle, subtitle_font)
        if show_modal:
            draw_subtitle_modal(surface, frames, modal_title_font, modal_body_font)
        pygame.display.flip()

    pygame.quit()


def main() -> None:
    args = parse_args()
    scene = choose_scene(load_scenes(args.scenes_file), args.scene_id)
    frames = build_animation_frames(scene, args.model_path)
    run_demo(scene, frames, args.width, args.height)


if __name__ == "__main__":
    main()
