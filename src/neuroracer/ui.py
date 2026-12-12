"""ui.py — Three-page interactive Pygame application for NeuroRacer.

Pages:
1. Home Lobby ("home")     — Visual 3-card launcher + track selector
2. Solo Play ("solo")      — Human single-player practice with countdown, PB & live prompts
3. AI Evolution ("evolve") — 60-agent NeuroMario evolution lab with live step-by-step alerts
4. Human vs AI ("race")    — Head-to-head race vs AI Champion with overtake alerts & result card

Every page provides clear, non-blocking Traditional Chinese status notifications so
users always know what the system or algorithm is currently doing.
"""

from __future__ import annotations

import colorsys
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pygame

from .core import INPUT_NAMES, OUTPUT_NAMES, Genome
from .evolution import Evolution
from .game import FPS, MAX_SPEED, RacerGame
from .track import WORLD_H, WORLD_W, Track, build_track

WIN_W = 1360
WIN_H = 800

ARENA_RECT = pygame.Rect(16, 68, WORLD_W, WORLD_H)
BRAIN_RECT = pygame.Rect(872, 68, 472, 356)
CHART_RECT = pygame.Rect(872, 438, 472, 230)
POP_RECT = pygame.Rect(16, 682, 1328, 104)

# Dark scientific lab palette
C_BG = (11, 14, 21)
C_PANEL = (17, 22, 33)
C_PANEL_ALT = (23, 30, 44)
C_BORDER = (38, 49, 71)
C_TEXT = (234, 240, 248)
C_MUTED = (142, 158, 184)
C_CYAN = (56, 189, 248)
C_ORANGE = (251, 146, 60)
C_GOLD = (250, 204, 21)
C_GREEN = (52, 211, 153)
C_RED = (248, 113, 113)
C_MAGENTA = (232, 121, 249)
C_LAVENDER = (167, 139, 250)

SPEED_OPTIONS: tuple[tuple[str, int], ...] = (
    ("1x", 1),
    ("5x", 5),
    ("20x", 20),
    ("MAX", 0),
)

TRACK_SHORT_NAMES: tuple[str, ...] = ("1:Club", "2:Alpine", "3:Monaco", "4:隨機")
TRACK_ZH_DESC: tuple[tuple[str, str, str], ...] = (
    ("Track 1 · 俱樂部減速彎", "中等 · 寬度 35px · 2 路障", "適合上手與觀察快速收斂"),
    ("Track 2 · 高山連續髮夾彎", "困難 · 寬度 29px · 4 路障", "經典停滯平台與突破測試"),
    ("Track 3 · 摩納哥極限街道", "極難 · 寬度 25px · 6 路障", "極窄急彎與密集路障閃避"),
    ("Track 4 · 隨機生成賽道", "困難 · 寬度 28px · 5 路障", "依種子生成多彎泛化賽道"),
)


def _load_cjk_font(size: int, bold: bool = False) -> pygame.font.Font:
    """Load a crisp Traditional Chinese capable font on macOS/Windows/Linux."""
    candidates = (
        [
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/PingFang.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return pygame.font.Font(path, size)
            except Exception:
                continue
    return pygame.font.SysFont(
        "PingFang TC,Microsoft JhengHei,Noto Sans CJK TC,Heiti TC,sans-serif",
        size,
        bold=bold,
    )


def _hsl_to_rgb(h_deg: float, s: float = 0.78, l: float = 0.58) -> tuple[int, int, int]:
    r, g, b = colorsys.hls_to_rgb((h_deg % 360.0) / 360.0, l, s)
    return int(r * 255), int(g * 255), int(b * 255)


def _lerp_color(
    c1: tuple[int, int, int], c2: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _act_color(val: float) -> tuple[int, int, int]:
    """Map tanh activation [-1, +1] to deep blue -> slate -> bright orange."""
    v = max(-1.0, min(1.0, float(val)))
    neutral = (34, 43, 61)
    if v >= 0.0:
        return _lerp_color(neutral, (255, 168, 52), v)
    return _lerp_color(neutral, (42, 165, 245), -v)


@dataclass
class Button:
    rect: pygame.Rect
    label: str
    action: str
    active: bool = False
    accent: tuple[int, int, int] = C_CYAN


@dataclass
class Notice:
    title: str
    detail: str
    accent: tuple[int, int, int]
    timer: int
    max_timer: int


def _render_track_surface(track: Track) -> pygame.Surface:
    """Pre-render static track background, kerbs, asphalt, racing line, start gate & obstacles."""
    surf = pygame.Surface((WORLD_W, WORLD_H))
    theme = track.theme
    surf.fill(theme.bg)

    for gx in range(0, WORLD_W, 40):
        pygame.draw.line(surf, theme.grass_accent, (gx, 0), (gx, WORLD_H), 1)
    for gy in range(0, WORLD_H, 40):
        pygame.draw.line(surf, theme.grass_accent, (0, gy), (WORLD_W, gy), 1)

    n = track.num_cp
    hw = track.half_width

    def _quad(i: int, w_expand: float) -> list[tuple[float, float]]:
        j = (i + 1) % n
        p0 = track.center[i]
        p1 = track.center[j]
        n0 = track.normal[i] * (hw + w_expand)
        n1 = track.normal[j] * (hw + w_expand)
        return [
            (float(p0[0] - n0[0]), float(p0[1] - n0[1])),
            (float(p1[0] - n1[0]), float(p1[1] - n1[1])),
            (float(p1[0] + n1[0]), float(p1[1] + n1[1])),
            (float(p0[0] + n0[0]), float(p0[1] + n0[1])),
        ]

    shadow_col = (10, 13, 18)
    for i in range(n):
        pygame.draw.polygon(surf, shadow_col, _quad(i, 9.0))

    for i in range(n):
        kerb_col = theme.kerb_a if (i // 2) % 2 == 0 else theme.kerb_b
        pygame.draw.polygon(surf, kerb_col, _quad(i, 4.5))

    for i in range(n):
        pygame.draw.polygon(surf, theme.asphalt, _quad(i, 0.0))

    left_pts = [(float(p[0]), float(p[1])) for p in track.left_wall]
    right_pts = [(float(p[0]), float(p[1])) for p in track.right_wall]
    pygame.draw.lines(surf, theme.asphalt_edge, True, left_pts, 2)
    pygame.draw.lines(surf, theme.asphalt_edge, True, right_pts, 2)

    for i in range(0, n, 2):
        j = (i + 1) % n
        p0 = (float(track.center[i, 0]), float(track.center[i, 1]))
        p1 = (float(track.center[j, 0]), float(track.center[j, 1]))
        pygame.draw.line(surf, (66, 74, 92), p0, p1, 1)

    c0 = track.center[0]
    t0 = track.tangent[0]
    n0 = track.normal[0]
    stripes = 10
    stripe_w = (2.0 * hw) / stripes
    for s in range(stripes):
        for row in range(2):
            lat0 = -hw + s * stripe_w
            lat1 = lat0 + stripe_w
            fwd0 = (row - 1) * 6.0
            fwd1 = fwd0 + 6.0
            col = (242, 245, 250) if (s + row) % 2 == 0 else (24, 28, 36)
            pts = [
                (
                    float(c0[0] + n0[0] * lat0 + t0[0] * fwd0),
                    float(c0[1] + n0[1] * lat0 + t0[1] * fwd0),
                ),
                (
                    float(c0[0] + n0[0] * lat1 + t0[0] * fwd0),
                    float(c0[1] + n0[1] * lat1 + t0[1] * fwd0),
                ),
                (
                    float(c0[0] + n0[0] * lat1 + t0[0] * fwd1),
                    float(c0[1] + n0[1] * lat1 + t0[1] * fwd1),
                ),
                (
                    float(c0[0] + n0[0] * lat0 + t0[0] * fwd1),
                    float(c0[1] + n0[1] * lat0 + t0[1] * fwd1),
                ),
            ]
            pygame.draw.polygon(surf, col, pts)

    arrow_c = c0 + t0 * 26.0
    tip = arrow_c + t0 * 11.0
    left_wing = arrow_c - t0 * 4.0 - n0 * 8.0
    right_wing = arrow_c - t0 * 4.0 + n0 * 8.0
    pygame.draw.polygon(
        surf,
        (95, 112, 140),
        [
            (float(tip[0]), float(tip[1])),
            (float(left_wing[0]), float(left_wing[1])),
            (float(right_wing[0]), float(right_wing[1])),
        ],
    )

    # On-track chicane barriers / hazard cones
    for ox, oy, orad in track.obstacles:
        ix, iy, ir = int(round(ox)), int(round(oy)), max(4, int(round(orad)))
        pygame.draw.circle(surf, (12, 14, 20), (ix + 2, iy + 2), ir + 2)
        pygame.draw.circle(surf, (238, 92, 42), (ix, iy), ir)
        pygame.draw.circle(surf, (248, 250, 252), (ix, iy), max(2, int(ir * 0.62)), 2)
        pygame.draw.circle(surf, (30, 34, 44), (ix, iy), max(1, int(ir * 0.28)))

    return surf


def _draw_car(
    surf: pygame.Surface,
    x: float,
    y: float,
    angle: float,
    body_color: tuple[int, int, int],
    *,
    alpha: int = 255,
    highlight: bool = False,
    braking: bool = False,
    scale: float = 1.0,
) -> None:
    """Draw a sleek rotated top-down GT/F1 racer onto `surf`."""
    ca = math.cos(angle)
    sa = math.sin(angle)

    def _pt(lx: float, ly: float) -> tuple[float, float]:
        lx *= scale
        ly *= scale
        return (x + lx * ca - ly * sa, y + lx * sa + ly * ca)

    hull = [
        _pt(11.0, -3.5),
        _pt(13.0, 0.0),
        _pt(11.0, 3.5),
        _pt(-9.5, 5.5),
        _pt(-11.0, 4.0),
        _pt(-11.0, -4.0),
        _pt(-9.5, -5.5),
    ]
    cockpit = [
        _pt(4.0, -2.5),
        _pt(-3.5, -3.0),
        _pt(-4.5, 0.0),
        _pt(-3.5, 3.0),
        _pt(4.0, 2.5),
    ]

    if alpha < 255:
        car_surf = pygame.Surface((36, 36), pygame.SRCALPHA)
        ox, oy = 18.0 - x, 18.0 - y
        hull_local = [(px + ox, py + oy) for px, py in hull]
        cockpit_local = [(px + ox, py + oy) for px, py in cockpit]
        pygame.draw.polygon(car_surf, (*body_color, alpha), hull_local)
        pygame.draw.polygon(car_surf, (15, 22, 34, min(255, alpha + 30)), cockpit_local)
        surf.blit(car_surf, (int(x - 18), int(y - 18)))
        return

    if highlight:
        glow = pygame.Surface((48, 48), pygame.SRCALPHA)
        pygame.draw.circle(glow, (*body_color, 55), (24, 24), 17)
        surf.blit(glow, (int(x - 24), int(y - 24)))

    pygame.draw.polygon(surf, body_color, hull)
    pygame.draw.polygon(surf, (16, 22, 34), cockpit)
    if highlight:
        pygame.draw.polygon(surf, (255, 255, 255), hull, 1)
        pygame.draw.circle(surf, (255, 252, 220), _pt(11.0, -2.8), 1.8)
        pygame.draw.circle(surf, (255, 252, 220), _pt(11.0, 2.8), 1.8)
    if braking:
        pygame.draw.circle(surf, (255, 65, 65), _pt(-10.5, -3.2), 2.3)
        pygame.draw.circle(surf, (255, 65, 65), _pt(-10.5, 3.2), 2.3)


class NeuroRacerApp:
    """Three-page Pygame desktop lab: Home Lobby, Solo Play, AI Evolution, Human vs AI."""

    def __init__(
        self,
        *,
        track_id: int = 0,
        pop_size: int = 60,
        mutation: float = 0.08,
        seed: int = 42,
        warmup: int = 0,
        target_laps: int = 1,
        start_page: str = "home",
        load_path: str | None = None,
    ) -> None:
        pygame.init()
        pygame.display.set_caption("NeuroRacer — 三介面神經演化自駕賽車實驗室")
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.clock = pygame.time.Clock()

        # Crisp Traditional Chinese + monospace fonts
        self.font_hero = _load_cjk_font(32, bold=True)
        self.font_title = _load_cjk_font(20, bold=True)
        self.font_lg = _load_cjk_font(16, bold=True)
        self.font_md = _load_cjk_font(13, bold=True)
        self.font_sm = _load_cjk_font(12, bold=False)
        self.font_xs = _load_cjk_font(11, bold=False)
        self.font_big_num = _load_cjk_font(76, bold=True)

        self.track_id = track_id % 4
        self.pop_size = pop_size
        self.mutation = mutation
        self.seed = seed
        self.proc_seed = seed
        self.target_laps = max(1, int(target_laps))

        self.page: str = start_page if start_page in ("home", "solo", "evolve", "race") else "home"
        self.paused = False
        self.speed_idx = 0
        self.show_rays = True
        self.pinned_idx: int | None = None
        self.pulse_phase: float = 0.0

        # Active notification banner + rolling live event log
        self.notice: Notice | None = None
        self.event_log: list[tuple[str, tuple[int, int, int]]] = []

        # Evolution milestone tracking
        self.announced_first_win: bool = False
        self.announced_best_lap: float | None = None

        # Solo Play state
        self.solo_game: RacerGame | None = None
        self.solo_outs: tuple[bool, bool, bool, bool] = (False, False, False, False)
        self.solo_countdown: int = 0
        self.solo_milestone_pct: int = 0
        self.solo_finished_announced: bool = False
        self.solo_pb: dict[int, float] = {}
        self.solo_runs: list[tuple[str, str, float]] = []  # (status, time_or_prog, avg_speed)
        self.solo_new_pb: bool = False

        # Human vs AI Race state
        self.human_game: RacerGame | None = None
        self.ghost_game: RacerGame | None = None
        self.ghost_genome: Genome | None = None
        self.ghost_acts: list[np.ndarray] = []
        self.ghost_obs: np.ndarray = np.zeros((11,), dtype=np.float32)
        self.ghost_outs: tuple[bool, bool, bool, bool] = (False, False, False, False)
        self.human_outs: tuple[bool, bool, bool, bool] = (False, False, False, False)
        self.race_countdown: int = 0
        self.race_leader_state: str = "tie"
        self.race_human_notified: bool = False
        self.race_ai_notified: bool = False
        self.race_scored: bool = False
        self.race_human_wins: int = 0
        self.race_ai_wins: int = 0

        # UI hit targets
        self.node_positions: list[list[tuple[float, float]]] = []
        self.buttons: list[Button] = []
        self.overlay_buttons: list[Button] = []
        self.home_cards: list[tuple[pygame.Rect, str]] = []
        self.home_track_btns: list[tuple[pygame.Rect, int]] = []
        self.follow_btn = pygame.Rect(BRAIN_RECT.right - 106, BRAIN_RECT.y + 8, 96, 22)

        self.track: Track
        self.track_surf: pygame.Surface
        self.evo: Evolution
        self._init_track_and_evo(reset_seed=False)

        if load_path:
            self._load_champion_file(Path(load_path))

        if warmup > 0:
            for _ in range(warmup):
                self.evo.run_current_generation()
                self.evo.next_generation()
            if self.page == "home":
                self.page = "evolve"
            self._push_notice(
                f"已完成預訓練（{warmup} 代）",
                f"目前最高適應度 {self.evo.best_ever:.0f}，開始即時演化展示",
                C_GREEN,
                duration=220,
            )

        if self.page != "home":
            self._enter_page(self.page, initial=True)
        self._build_header_buttons()

    def _push_notice(
        self,
        title: str,
        detail: str = "",
        accent: tuple[int, int, int] = C_CYAN,
        duration: int = 190,
        log: bool = True,
    ) -> None:
        """Display a prominent non-blocking notification banner and record it in the event log."""
        self.notice = Notice(title=title, detail=detail, accent=accent, timer=duration, max_timer=duration)
        if log:
            summary = f"{title} — {detail}" if detail else title
            self.event_log.append((summary, accent))
            if len(self.event_log) > 6:
                self.event_log.pop(0)

    def _init_track_and_evo(self, reset_seed: bool = False) -> None:
        if reset_seed:
            self.seed = (self.seed + 137) & 0xFFFF
            if self.track_id == 3:
                self.proc_seed += 1
        self.track = build_track(self.track_id, seed=self.proc_seed)
        self.track_surf = _render_track_surface(self.track)
        self.evo = Evolution(
            lambda: RacerGame(self.track, target_laps=self.target_laps),
            size=self.pop_size,
            mutation=self.mutation,
            seed=self.seed,
        )
        self.pinned_idx = None
        self.announced_first_win = False
        self.announced_best_lap = None
        self._compute_brain_layout()

        if self.page == "solo":
            self._reset_solo()
        elif self.page == "race":
            self._reset_race_mode()

    def _enter_page(self, target_page: str, initial: bool = False) -> None:
        self.page = target_page
        self.paused = False
        if target_page == "home":
            self.notice = None
        elif target_page == "solo":
            self._reset_solo()
            self._push_notice(
                "【頁面一：單人試玩模式】",
                "使用 WASD 或方向鍵駕駛，Space 煞車，按 R 可隨時重新起跑",
                C_CYAN,
                duration=230,
            )
        elif target_page == "evolve":
            if not initial:
                self._push_notice(
                    f"【頁面二：AI 演化模式】第 {self.evo.generation} 代執行中",
                    "60 個神經網路同步探索賽道，可點上方 5x / 20x / MAX 加速演化",
                    C_GREEN,
                    duration=230,
                )
        elif target_page == "race":
            self._reset_race_mode()
        self._build_header_buttons()

    def _reset_solo(self) -> None:
        self.solo_game = RacerGame(self.track, target_laps=self.target_laps)
        self.solo_outs = (False, False, False, False)
        self.solo_countdown = 120  # 2.0s crisp 3-2-1 countdown
        self.solo_milestone_pct = 0
        self.solo_finished_announced = False
        self.solo_new_pb = False

    def _reset_race_mode(self) -> None:
        self.human_game = RacerGame(self.track, target_laps=self.target_laps)
        self.ghost_game = RacerGame(self.track, target_laps=self.target_laps)

        source_note = ""
        if self.evo.champion is not None and self.evo.first_win_gen > 0:
            self.ghost_genome = self.evo.champion.clone()
            lap_s = f"{self.evo.best_lap_ever:.2f}s" if self.evo.best_lap_ever else "--"
            source_note = f"對手：第 {self.evo.champion_gen} 代 AI 冠軍（最快圈速 {lap_s}）"
        else:
            # Try loading a previously saved champion for this track
            saved = self._champion_path()
            if saved.exists():
                g, meta = Genome.load(saved)
                self.ghost_genome = g.clone()
                self.evo.champion = g.clone()
                self.evo.champion_gen = int(meta.get("generation", 0))
                source_note = f"已自動載入存檔冠軍（第 {self.evo.champion_gen} 代），準備起跑！"
            elif self.evo.champion is not None:
                self.ghost_genome = self.evo.champion.clone()
                source_note = f"對手：目前第 {self.evo.champion_gen} 代領先 AI（可點「快速訓練AI」強化對手）"
            else:
                leader = self.evo.leader_index()
                self.ghost_genome = self.evo.pop[leader].clone()
                source_note = "尚無完賽 AI 冠軍 — 點上方「快速訓練AI」即可立即演化出強勁對手！"

        self.ghost_acts = self.ghost_genome.make_acts()
        self.ghost_outs = (False, False, False, False)
        self.human_outs = (False, False, False, False)
        self.race_countdown = 120
        self.race_leader_state = "tie"
        self.race_human_notified = False
        self.race_ai_notified = False
        self.race_scored = False

        self._push_notice(
            "【頁面三：人機同場競速】",
            source_note,
            C_GOLD,
            duration=240,
        )

    def _quick_train_ai_opponent(self, gens: int = 20) -> None:
        """Fast headless burst so Race vs AI immediately gets a smart opponent."""
        # Draw an immediate "training..." overlay frame so the user sees live feedback
        self._push_notice(
            f"【正在快速訓練 AI 對手】自動無頭演化 {gens} 代...",
            "請稍候約 2–5 秒，完成後自動開始人機競速",
            C_ORANGE,
            duration=180,
            log=False,
        )
        self._render_frame()

        for _ in range(gens):
            self.evo.run_current_generation()
            self.evo.next_generation()

        if self.evo.champion is not None:
            self._save_champion(silent=True)
        self._reset_race_mode()
        lap_txt = f"最快圈速 {self.evo.best_lap_ever:.2f}s" if self.evo.best_lap_ever else f"最高進度 {max(h.best_progress for h in self.evo.history)*100:.1f}%"
        self._push_notice(
            f"快速訓練完成（已達第 {self.evo.generation} 代）！",
            f"新對手：{lap_txt}，準備倒數起跑！",
            C_GREEN,
            duration=240,
        )

    def _compute_brain_layout(self) -> None:
        layers = self.evo.layers
        self.node_positions = []
        left_x = BRAIN_RECT.x + 62
        right_x = BRAIN_RECT.right - 62
        top_y = BRAIN_RECT.y + 52
        bot_y = BRAIN_RECT.bottom - 24
        n_layers = len(layers)
        for l_idx, count in enumerate(layers):
            lx = left_x + (right_x - left_x) * (l_idx / max(1, n_layers - 1))
            pts: list[tuple[float, float]] = []
            for n_idx in range(count):
                if count == 1:
                    ly = (top_y + bot_y) * 0.5
                else:
                    pad = 12 if count < 6 else 0
                    ly = (top_y + pad) + ((bot_y - pad) - (top_y + pad)) * (
                        n_idx / (count - 1)
                    )
                pts.append((lx, ly))
            self.node_positions.append(pts)

    def _build_header_buttons(self) -> None:
        self.buttons = []
        if self.page == "home":
            return

        y = 13
        h = 30
        x = 152

        # Home + 3 Mode Page Tabs
        self.buttons.append(Button(pygame.Rect(x, y, 52, h), "大廳", "page_home", accent=C_MUTED))
        x += 56
        mode_tabs = [
            ("1.單人試玩", "page_solo", C_CYAN),
            ("2.AI演化", "page_evolve", C_GREEN),
            ("3.人機競速", "page_race", C_GOLD),
        ]
        for lbl, act, acc in mode_tabs:
            w = 82 if "單人" in lbl or "人機" in lbl else 76
            is_act = self.page == act.split("_")[1]
            self.buttons.append(Button(pygame.Rect(x, y, w, h), lbl, act, active=is_act, accent=acc))
            x += w + 4

        x += 12
        # Track selector pills (shared across all 3 pages)
        for idx, lbl in enumerate(TRACK_SHORT_NAMES):
            w = 60 if idx in (0, 3) else 68
            self.buttons.append(
                Button(pygame.Rect(x, y, w, h), lbl, f"track_{idx}", active=(self.track_id == idx), accent=C_CYAN)
            )
            x += w + 4

        x += 10
        # Page-specific right controls
        if self.page == "solo":
            self.buttons.append(Button(pygame.Rect(x, y, 86, h), "重新起跑(R)", "reset", accent=C_CYAN))
            x += 92
            ray_lbl = "感測線:開" if self.show_rays else "感測線:關"
            self.buttons.append(Button(pygame.Rect(x, y, 80, h), ray_lbl, "toggle_rays", active=self.show_rays, accent=C_GREEN))
        elif self.page == "evolve":
            play_lbl = "繼續" if self.paused else "暫停"
            self.buttons.append(Button(pygame.Rect(x, y, 48, h), play_lbl, "toggle_pause", active=self.paused, accent=C_ORANGE))
            x += 52
            self.buttons.append(Button(pygame.Rect(x, y, 56, h), "下一代", "next_gen"))
            x += 60
            self.buttons.append(Button(pygame.Rect(x, y, 46, h), "重置", "reset"))
            x += 52
            for idx, (lbl, _) in enumerate(SPEED_OPTIONS):
                w = 34 if len(lbl) <= 2 else 42
                self.buttons.append(
                    Button(pygame.Rect(x, y, w, h), lbl, f"speed_{idx}", active=(self.speed_idx == idx), accent=C_GREEN)
                )
                x += w + 4
            x += 6
            self.buttons.append(Button(pygame.Rect(x, y, 68, h), "匯出CSV", "export_data", accent=C_LAVENDER))
            x += 72
            self.buttons.append(Button(pygame.Rect(x, y, 46, h), "存檔", "save"))
            x += 50
            self.buttons.append(Button(pygame.Rect(x, y, 46, h), "載入", "load"))
        elif self.page == "race":
            self.buttons.append(Button(pygame.Rect(x, y, 80, h), "重新比賽(R)", "reset", accent=C_GOLD))
            x += 86
            self.buttons.append(Button(pygame.Rect(x, y, 118, h), "快速訓練AI(+20代)", "quick_train", accent=C_ORANGE))
            x += 124
            ray_lbl = "AI雷射:開" if self.show_rays else "AI雷射:關"
            self.buttons.append(Button(pygame.Rect(x, y, 82, h), ray_lbl, "toggle_rays", active=self.show_rays, accent=C_GREEN))

    def _champion_path(self) -> Path:
        out_dir = Path("champions")
        out_dir.mkdir(exist_ok=True)
        return out_dir / f"track_{self.track_id + 1}_champion.json"

    def _save_champion(self, silent: bool = False) -> None:
        genome = self.evo.champion or self.evo.pop[self.evo.leader_index()]
        path = self._champion_path()
        genome.save(
            path,
            metadata={
                "track_id": self.track_id,
                "track_name": self.track.name,
                "difficulty": self.track.difficulty,
                "generation": self.evo.champion_gen or self.evo.generation,
                "best_fitness": round(self.evo.best_ever, 2),
                "best_lap_sec": self.evo.best_lap_ever,
            },
        )
        if not silent:
            self._push_notice("已儲存 AI 冠軍模型", f"路徑：{path}", C_GREEN, duration=170)

    def _load_champion_file(self, path: Path) -> None:
        if not path.exists():
            self._push_notice("尚未找到冠軍存檔", f"{path} 不存在，請先訓練或存檔", C_ORANGE, duration=180)
            return
        genome, meta = Genome.load(path)
        self.evo.champion = genome.clone()
        self.evo.pop[0] = genome.clone()
        self.evo.origin[0] = "elite"
        self.evo.games[0].reset()
        self.pinned_idx = 0
        if self.page == "race":
            self._reset_race_mode()
        fit = meta.get("best_fitness", "?")
        self._push_notice("已載入 AI 冠軍模型", f"{path.name}（適應度 {fit}）", C_CYAN, duration=190)

    def _export_data(self) -> None:
        if not self.evo.history:
            self._push_notice("尚無可匯出數據", "請等第 1 代完成後再按匯出（或按 N 快轉）", C_ORANGE, duration=180)
            return
        stem = f"track{self.track_id + 1}_seed{self.seed}_g{len(self.evo.history)}"
        csv_path = self.evo.export_csv(Path("data") / f"{stem}.csv")
        self.evo.export_summary_json(
            Path("data") / f"{stem}_summary.json",
            extra_meta={
                "track_id": self.track_id + 1,
                "track_name": self.track.name,
                "difficulty": self.track.difficulty,
                "half_width": self.track.half_width,
                "obstacles": len(self.track.obstacles),
                "target_laps": self.target_laps,
            },
        )
        self._push_notice(
            f"已匯出第 1–{len(self.evo.history)} 代實驗數據！",
            f"CSV + JSON 已存至 {csv_path}",
            C_LAVENDER,
            duration=210,
        )

    def _check_evolve_milestones(self, on_gen_end: bool = False) -> None:
        """Emit step-by-step Chinese algorithm notifications during AI Evolution."""
        winners = [
            (i, g, t)
            for i, g in enumerate(self.evo.games)
            if g.won and (t := g.lap_time_sec()) is not None
        ]
        if winners:
            best_i, best_g, best_lap = min(winners, key=lambda item: item[2])
            syn = self.evo.pop[best_i].active_count()
            tot = self.evo.pop[best_i].total_count()
            fit = best_g.fitness()

            if not self.announced_first_win:
                self.announced_first_win = True
                self.announced_best_lap = best_lap
                self.evo.champion = self.evo.pop[best_i].clone()
                self.evo.champion_gen = self.evo.generation
                self._save_champion(silent=True)
                self._push_notice(
                    f"首度完賽突破！（第 {self.evo.generation} 代）",
                    f"圈速 {best_lap:.2f}s ｜ 適應度 {fit:.0f} ｜ 活躍連線 {syn}/{tot} ｜ 已自動存檔冠軍",
                    C_GREEN,
                    duration=280,
                )
                return

            if self.announced_best_lap is not None and best_lap <= self.announced_best_lap - 0.05:
                delta = self.announced_best_lap - best_lap
                self.announced_best_lap = best_lap
                self.evo.champion = self.evo.pop[best_i].clone()
                self.evo.champion_gen = self.evo.generation
                self._save_champion(silent=True)
                self._push_notice(
                    f"刷新最快圈速紀錄！{best_lap:.2f}s（快了 -{delta:.2f}s）",
                    f"第 {self.evo.generation} 代 ｜ 完賽 {len(winners)}/{self.evo.size} 台 ｜ 已更新冠軍存檔",
                    C_GOLD,
                    duration=220,
                )
                return

        # Generation transition explanation (only when no celebration banner is actively showing)
        if on_gen_end and self.evo.last_summary is not None:
            entry = self.evo.last_summary.entry
            if self.notice is None or self.notice.timer < 60:
                if self.evo.stagnation >= 2:
                    self._push_notice(
                        f"停滯第 {self.evo.stagnation} 代 → 自適應突變加速（{self.evo.mutation_rate * 100:.1f}%）",
                        f"第 {entry.gen} 代最高進度 {entry.best_progress * 100:.1f}%，提高突變率嘗試跳脫瓶頸",
                        C_ORANGE,
                        duration=140,
                    )
                else:
                    self._push_notice(
                        f"第 {entry.gen} 代完成 → 繁衍第 {entry.gen + 1} 代",
                        f"最高進度 {entry.best_progress * 100:.1f}%（完賽 {entry.wins} 台）｜保留 8% 菁英＋錦標賽交配突變",
                        C_CYAN,
                        duration=130,
                    )

    def _handle_action(self, action: str) -> None:
        if action.startswith("page_"):
            self._enter_page(action.split("_")[1])
            return
        if action.startswith("track_"):
            tid = int(action.split("_")[1])
            if tid == 3 and self.track_id == 3:
                self.proc_seed += 1
            self.track_id = tid
            self._init_track_and_evo(reset_seed=False)
            self._push_notice(
                f"已切換賽道：{self.track.name}",
                f"難度：{self.track.difficulty} ｜ 路寬 {self.track.half_width * 2:.0f}px ｜ 路障 {len(self.track.obstacles)} 座",
                C_CYAN,
                duration=180,
            )
        elif action == "toggle_pause":
            self.paused = not self.paused
            self._push_notice(
                "已暫停演化" if self.paused else "已繼續演化",
                "按 Space 可隨時切換暫停／繼續",
                C_ORANGE if self.paused else C_GREEN,
                duration=120,
                log=False,
            )
        elif action == "next_gen":
            if self.page == "evolve":
                self.evo.run_current_generation()
                self._check_evolve_milestones(on_gen_end=True)
                self.evo.next_generation()
        elif action == "reset":
            if self.page == "solo":
                self._reset_solo()
                self._push_notice("重新開始單人試玩", "準備倒數起跑！", C_CYAN, duration=120, log=False)
            elif self.page == "race":
                self._reset_race_mode()
            else:
                self._init_track_and_evo(reset_seed=True)
                self._push_notice(
                    "已重置 AI 族群（全新種子）",
                    f"Seed = {self.seed}，第 1 代 60 個隨機網路重新探索",
                    C_ORANGE,
                    duration=180,
                )
        elif action.startswith("speed_"):
            self.speed_idx = int(action.split("_")[1])
            lbl, _ = SPEED_OPTIONS[self.speed_idx]
            self._push_notice(
                f"模擬倍速已切換為 {lbl}",
                "MAX 模式每幀直接跑完一整代，可快速收集多代數據" if lbl == "MAX" else "即時觀察車輛過彎與神經訊號變化",
                C_GREEN,
                duration=130,
                log=False,
            )
        elif action == "toggle_rays":
            self.show_rays = not self.show_rays
            self._push_notice(
                "已開啟雷射測距感測線" if self.show_rays else "已關閉雷射測距感測線",
                "7 道雷射線即時顯示與賽道牆及路障的距離",
                C_CYAN,
                duration=110,
                log=False,
            )
        elif action == "quick_train":
            self._quick_train_ai_opponent(gens=20)
        elif action == "export_data":
            self._export_data()
        elif action == "save":
            self._save_champion()
        elif action == "load":
            self._load_champion_file(self._champion_path())
        self._build_header_buttons()

    def _handle_events(self) -> bool:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return False
            if ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_ESCAPE:
                    if self.page != "home":
                        self._enter_page("home")
                    else:
                        return False
                elif self.page == "home":
                    if k == pygame.K_1:
                        self._enter_page("solo")
                    elif k == pygame.K_2:
                        self._enter_page("evolve")
                    elif k == pygame.K_3:
                        self._enter_page("race")
                else:
                    if k == pygame.K_r:
                        self._handle_action("reset")
                    elif k == pygame.K_v:
                        self._handle_action("toggle_rays")
                    elif k == pygame.K_1:
                        self._handle_action("track_0")
                    elif k == pygame.K_2:
                        self._handle_action("track_1")
                    elif k == pygame.K_3:
                        self._handle_action("track_2")
                    elif k == pygame.K_4:
                        self._handle_action("track_3")
                    elif self.page == "evolve":
                        if k == pygame.K_SPACE:
                            self._handle_action("toggle_pause")
                        elif k == pygame.K_n:
                            self._handle_action("next_gen")
                        elif k == pygame.K_f:
                            self.pinned_idx = None
                        elif k == pygame.K_e:
                            self._handle_action("export_data")
                        elif k == pygame.K_s:
                            self._handle_action("save")
                        elif k == pygame.K_l:
                            self._handle_action("load")
                        elif k in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
                            self.speed_idx = max(0, self.speed_idx - 1)
                            self._build_header_buttons()
                        elif k in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS):
                            self.speed_idx = min(len(SPEED_OPTIONS) - 1, self.speed_idx + 1)
                            self._build_header_buttons()

            elif ev.type == pygame.MOUSEBUTTONDOWN:
                mx, my = ev.pos
                if ev.button == 3 and self.page == "evolve":
                    self.pinned_idx = None
                elif ev.button == 1:
                    if self.page == "home":
                        for rect, page_name in self.home_cards:
                            if rect.collidepoint(mx, my):
                                self._enter_page(page_name)
                                break
                        else:
                            for rect, tid in self.home_track_btns:
                                if rect.collidepoint(mx, my):
                                    if tid == 3 and self.track_id == 3:
                                        self.proc_seed += 1
                                    self.track_id = tid
                                    self._init_track_and_evo(reset_seed=False)
                                    break
                    else:
                        # Check clickable result card overlay buttons first (when visible)
                        handled_overlay = False
                        for btn in self.overlay_buttons:
                            if btn.rect.collidepoint(mx, my):
                                self._handle_action(btn.action)
                                handled_overlay = True
                                break
                        if handled_overlay:
                            continue

                        # Clicking top-left brand returns to home lobby
                        if pygame.Rect(10, 6, 136, 44).collidepoint(mx, my):
                            self._enter_page("home")
                            continue
                        for btn in self.buttons:
                            if btn.rect.collidepoint(mx, my):
                                self._handle_action(btn.action)
                                break
                        else:
                            if self.page == "evolve":
                                if self.pinned_idx is not None and self.follow_btn.collidepoint(mx, my):
                                    self.pinned_idx = None
                                elif POP_RECT.collidepoint(mx, my):
                                    bar_area_x = POP_RECT.x + 12
                                    bar_area_w = POP_RECT.width - 24
                                    rel = (mx - bar_area_x) / max(1, bar_area_w)
                                    if 0.0 <= rel < 1.0:
                                        idx = int(rel * self.evo.size)
                                        self.pinned_idx = max(0, min(self.evo.size - 1, idx))
                                        self._push_notice(
                                            f"已鎖定觀察賽車 #{self.pinned_idx + 1:02d}",
                                            "右上角同步顯示該車神經網路與感測狀態（右鍵恢復追蹤領先者）",
                                            C_CYAN,
                                            duration=140,
                                            log=False,
                                        )
        return True

    def _read_human_keys(self) -> tuple[bool, bool, bool, bool]:
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        gas = keys[pygame.K_UP] or keys[pygame.K_w]
        brake = keys[pygame.K_DOWN] or keys[pygame.K_s] or keys[pygame.K_SPACE]
        return bool(left), bool(right), bool(gas), bool(brake)

    def _step_simulation(self) -> None:
        if self.notice is not None:
            self.notice.timer -= 1
            if self.notice.timer <= 0:
                self.notice = None

        if self.page == "home":
            return

        self.pulse_phase = (self.pulse_phase + 0.035) % 1.0

        # --- Page 1: Solo Play ---
        if self.page == "solo":
            assert self.solo_game is not None
            self.solo_outs = self._read_human_keys()
            if self.solo_countdown > 0:
                self.solo_countdown -= 1
                if self.solo_countdown == 0:
                    self._push_notice("GO！開始計時", "躲開橘白路障與護欄，全速衝線！", C_GREEN, duration=100, log=False)
                return

            if self.solo_game.alive and not self.solo_game.won:
                self.solo_game.step(*self.solo_outs)
                pct = int(self.solo_game.progress() * 100)
                for mark, msg in (
                    (25, "通過 25% 賽段 — 節奏很穩！"),
                    (50, "賽程過半（50%）— 注意後方急彎與路障！"),
                    (75, "最後衝刺（75%）— 終點就在前方！"),
                ):
                    if pct >= mark > self.solo_milestone_pct:
                        self.solo_milestone_pct = mark
                        self._push_notice(msg, f"目前用時 {self.solo_game.frame / FPS:.2f}s", C_CYAN, duration=110)

            if (self.solo_game.won or not self.solo_game.alive) and not self.solo_finished_announced:
                self.solo_finished_announced = True
                if self.solo_game.won:
                    lap = self.solo_game.lap_time_sec() or 0.0
                    prev_pb = self.solo_pb.get(self.track_id)
                    if prev_pb is None or lap < prev_pb:
                        self.solo_pb[self.track_id] = lap
                        self.solo_new_pb = True
                    self.solo_runs.insert(0, ("完賽", f"{lap:.2f}s", self.solo_game.avg_speed()))
                    self.solo_runs = self.solo_runs[:7]
                    self._push_notice(
                        "恭喜完賽！" + ("（刷新個人最佳紀錄！）" if self.solo_new_pb else ""),
                        f"本圈成績 {lap:.2f}s ｜ 平均車速 {self.solo_game.avg_speed():.2f}",
                        C_GREEN if self.solo_new_pb else C_CYAN,
                        duration=220,
                    )
                else:
                    prog = self.solo_game.progress() * 100.0
                    self.solo_runs.insert(0, ("撞車", f"{prog:.1f}%", self.solo_game.avg_speed()))
                    self.solo_runs = self.solo_runs[:7]
                    self._push_notice(
                        "撞上護欄或路障！",
                        f"本輪進度 {prog:.1f}% — 按 R 可立刻重新挑戰",
                        C_RED,
                        duration=180,
                    )
            return

        # --- Page 3: Human vs AI Race ---
        if self.page == "race":
            assert self.human_game is not None and self.ghost_game is not None and self.ghost_genome is not None
            self.human_outs = self._read_human_keys()
            if self.race_countdown > 0:
                self.race_countdown -= 1
                if self.race_countdown == 0:
                    self._push_notice("GO！人機競速開跑！", "超越金色 AI 冠軍並率先衝過終點線！", C_GOLD, duration=110)
                return

            if self.human_game.alive and not self.human_game.won:
                self.human_game.step(*self.human_outs)

            if self.ghost_game.alive and not self.ghost_game.won:
                self.ghost_game.observe(self.ghost_obs)
                out = self.ghost_genome.forward(self.ghost_obs, self.ghost_acts)
                self.ghost_outs = (
                    bool(out[0] > 0.0),
                    bool(out[1] > 0.0),
                    bool(out[2] > 0.0),
                    bool(out[3] > 0.0),
                )
                self.ghost_game.step(*self.ghost_outs)

            # Mid-race overtake & crash live commentary
            hp, gp = self.human_game.progress(), self.ghost_game.progress()
            if self.human_game.alive and self.ghost_game.alive and not self.human_game.won and not self.ghost_game.won:
                if hp > gp + 0.03 and self.race_leader_state != "human":
                    self.race_leader_state = "human"
                    self._push_notice("你超越 AI 取得領先！", f"目前領先 {(hp - gp) * 100:.1f}% 賽程", C_CYAN, duration=110)
                elif gp > hp + 0.03 and self.race_leader_state != "ai":
                    self.race_leader_state = "ai"
                    self._push_notice("AI 冠軍超車領先！", f"AI 暫時領先 {(gp - hp) * 100:.1f}% 賽程", C_GOLD, duration=110)

            if not self.race_human_notified and (self.human_game.won or not self.human_game.alive):
                self.race_human_notified = True
                if self.human_game.won and not self.ghost_game.won and self.ghost_game.alive:
                    self._push_notice(
                        f"你率先衝線（{self.human_game.lap_time_sec():.2f}s）！",
                        "等待 AI 冠軍完成比賽計算最終差距...",
                        C_GREEN,
                        duration=160,
                    )
                elif not self.human_game.alive and self.ghost_game.alive:
                    self._push_notice("你撞牆出局了！", "等待 AI 完賽或按 R 立即重賽", C_RED, duration=160)

            if not self.race_ai_notified and (self.ghost_game.won or not self.ghost_game.alive):
                self.race_ai_notified = True
                if not self.ghost_game.alive and self.human_game.alive and not self.human_game.won:
                    self._push_notice("AI 冠軍撞牆出局！", "太棒了！穩住開過終點就能獲勝！", C_GREEN, duration=160)
                elif self.ghost_game.won and self.human_game.alive and not self.human_game.won:
                    self._push_notice(
                        f"AI 冠軍已衝線（{self.ghost_game.lap_time_sec():.2f}s）！",
                        "繼續開完記錄你的圈速差距，或按 R 立刻重賽",
                        C_GOLD,
                        duration=160,
                    )

            h_done = self.human_game.won or not self.human_game.alive
            g_done = self.ghost_game.won or not self.ghost_game.alive
            if h_done and g_done and not self.race_scored:
                self.race_scored = True
                h_lap = self.human_game.lap_time_sec()
                g_lap = self.ghost_game.lap_time_sec()
                if self.human_game.won and (
                    not self.ghost_game.won
                    or (h_lap is not None and g_lap is not None and h_lap <= g_lap)
                ):
                    self.race_human_wins += 1
                    self._push_notice("比賽結束：你戰勝了 AI 冠軍！", "按 R 再比一場，或切換更難賽道挑戰", C_GREEN, duration=240)
                elif self.ghost_game.won:
                    self.race_ai_wins += 1
                    self._push_notice("比賽結束：AI 冠軍獲勝！", "按 R 再挑戰一次，觀察 AI 的進彎路線", C_GOLD, duration=240)
                else:
                    self._push_notice("比賽結束：雙方皆撞車（DNF）", "按 R 重新起跑！", C_ORANGE, duration=200)
            return

        # --- Page 2: AI Evolution ---
        if self.paused:
            return

        _, steps = SPEED_OPTIONS[self.speed_idx]
        if steps == 0:
            self.evo.run_current_generation()
            self._check_evolve_milestones(on_gen_end=True)
            self.evo.next_generation()
            for _ in range(18):
                if not self.evo.finished:
                    self.evo.tick()
                    self._check_evolve_milestones(on_gen_end=False)
            return

        for _ in range(steps):
            if self.evo.finished:
                self._check_evolve_milestones(on_gen_end=True)
                self.evo.next_generation()
            self.evo.tick()
            self._check_evolve_milestones(on_gen_end=False)
            if self.evo.finished:
                self._check_evolve_milestones(on_gen_end=True)
                self.evo.next_generation()

    def _focused_index(self) -> int:
        if self.pinned_idx is not None and 0 <= self.pinned_idx < self.evo.size:
            return self.pinned_idx
        return self.evo.leader_index()

    # ==================== DRAWING ====================

    def _draw_home_lobby(self) -> None:
        self.screen.fill(C_BG)
        self.home_cards = []
        self.home_track_btns = []

        # Subtle decorative background grid
        for gx in range(0, WIN_W, 48):
            pygame.draw.line(self.screen, (16, 21, 32), (gx, 0), (gx, WIN_H), 1)
        for gy in range(0, WIN_H, 48):
            pygame.draw.line(self.screen, (16, 21, 32), (0, gy), (WIN_W, gy), 1)

        # Hero Title
        hero = self.font_hero.render("NEURORACER  ·  神經演化自駕賽車實驗室", True, C_TEXT)
        sub = self.font_lg.render(
            "沿用 NeuroMario 神經演化架構（連線遮罩拓撲演化）｜請選擇下方任一頁面開始體驗",
            True,
            C_MUTED,
        )
        self.screen.blit(hero, ((WIN_W - hero.get_width()) // 2, 42))
        self.screen.blit(sub, ((WIN_W - sub.get_width()) // 2, 88))

        # Track picker row
        mx, my = pygame.mouse.get_pos()
        tr_lbl = self.font_md.render("選擇賽道難度：", True, C_TEXT)
        self.screen.blit(tr_lbl, (82, 146))
        tx = 200
        for idx, (t_title, t_spec, _) in enumerate(TRACK_ZH_DESC):
            r = pygame.Rect(tx, 134, 268, 52)
            self.home_track_btns.append((r, idx))
            selected = self.track_id == idx
            hovered = r.collidepoint(mx, my)
            bg = (24, 38, 58) if selected else ((24, 31, 46) if hovered else C_PANEL)
            border = C_CYAN if selected else (C_MUTED if hovered else C_BORDER)
            pygame.draw.rect(self.screen, bg, r, border_radius=8)
            pygame.draw.rect(self.screen, border, r, 2 if selected else 1, border_radius=8)
            self.screen.blit(self.font_md.render(t_title, True, C_TEXT if selected else C_MUTED), (r.x + 12, r.y + 8))
            self.screen.blit(self.font_xs.render(t_spec, True, C_CYAN if selected else C_MUTED), (r.x + 12, r.y + 29))
            tx += 280

        # Three Mode Cards
        cards_spec = [
            (
                "solo",
                "頁面一 · 單人試玩",
                "SOLO PLAY",
                C_CYAN,
                [
                    "• 玩家親自駕駛，熟悉 4 條窄彎與路障賽道",
                    "• WASD / 方向鍵控制，Space 煞車，R 重來",
                    "• 內建 3-2-1 倒數與 25% / 50% / 75% 進度提醒",
                    "• 可開啟雷射測距視覺，紀錄個人最佳圈速（PB）",
                ],
                "進入單人試玩  [按 1]",
            ),
            (
                "evolve",
                "頁面二 · AI 神經演化",
                "AI EVOLUTION LAB",
                C_GREEN,
                [
                    "• 60 台賽車同步演化，從撞牆學會完美過彎閃路障",
                    "• 即時顯示神經網路拓撲、演化曲線與個體狀態條",
                    "• 換代、停滯突變加速、首度完賽與破紀錄全程提醒",
                    "• 支援 1x–MAX 倍速與一鍵匯出 23 欄 CSV / JSON",
                ],
                "進入 AI 演化實驗室  [按 2]",
            ),
            (
                "race",
                "頁面三 · 人機同場競速",
                "HUMAN VS AI",
                C_GOLD,
                [
                    "• 玩家與最強演化 AI 冠軍同場起跑正面對決",
                    "• 右側同步即時窺看 AI 冠軍的大腦神經決策",
                    "• 支援一鍵「快速訓練 AI」立即產出強勁冠軍對手",
                    "• 賽中超車／落後／出局播報與賽後勝負結算卡",
                ],
                "進入人機競速  [按 3]",
            ),
        ]

        card_w, card_h = 382, 460
        gap = 26
        start_x = (WIN_W - (card_w * 3 + gap * 2)) // 2
        card_y = 222

        for idx, (page_key, title, eng, accent, bullets, cta) in enumerate(cards_spec):
            rect = pygame.Rect(start_x + idx * (card_w + gap), card_y, card_w, card_h)
            self.home_cards.append((rect, page_key))
            hovered = rect.collidepoint(mx, my)

            bg = _lerp_color(C_PANEL, accent, 0.08 if hovered else 0.02)
            pygame.draw.rect(self.screen, bg, rect, border_radius=14)
            pygame.draw.rect(self.screen, accent if hovered else C_BORDER, rect, 2 if hovered else 1, border_radius=14)

            # Top accent bar
            pygame.draw.rect(self.screen, accent, (rect.x + 18, rect.y + 18, 64, 5), border_radius=3)
            self.screen.blit(self.font_xs.render(eng, True, accent), (rect.x + 18, rect.y + 32))
            self.screen.blit(self.font_title.render(title, True, C_TEXT), (rect.x + 18, rect.y + 52))

            # Mini visual preview graphic inside card
            vis_rect = pygame.Rect(rect.x + 20, rect.y + 94, card_w - 40, 126)
            pygame.draw.rect(self.screen, (12, 16, 26), vis_rect, border_radius=10)
            pygame.draw.rect(self.screen, C_BORDER, vis_rect, 1, border_radius=10)
            self._draw_lobby_card_icon(vis_rect, page_key, accent)

            # Bullet points
            by = rect.y + 240
            for line in bullets:
                self.screen.blit(self.font_sm.render(line, True, C_TEXT), (rect.x + 20, by))
                by += 32

            # CTA button
            cta_rect = pygame.Rect(rect.x + 24, rect.bottom - 62, card_w - 48, 42)
            cta_bg = accent if hovered else _lerp_color(C_PANEL_ALT, accent, 0.25)
            cta_fg = (10, 14, 22) if hovered else C_TEXT
            pygame.draw.rect(self.screen, cta_bg, cta_rect, border_radius=8)
            pygame.draw.rect(self.screen, accent, cta_rect, 1, border_radius=8)
            t_cta = self.font_md.render(cta, True, cta_fg)
            self.screen.blit(
                t_cta,
                (cta_rect.centerx - t_cta.get_width() // 2, cta_rect.centery - t_cta.get_height() // 2),
            )

        footer = self.font_sm.render(
            "提示：進入任一頁面後，皆可隨時點選上方「1.單人試玩 / 2.AI演化 / 3.人機競速」自由切換，或按 Esc 返回大廳",
            True,
            C_MUTED,
        )
        self.screen.blit(footer, ((WIN_W - footer.get_width()) // 2, WIN_H - 54))

    def _draw_lobby_card_icon(self, rect: pygame.Rect, page_key: str, accent: tuple[int, int, int]) -> None:
        cx, cy = rect.centerx, rect.centery
        if page_key == "solo":
            # Stylized road curve + player car + laser rays
            pygame.draw.arc(self.screen, (52, 60, 78), (rect.x + 24, rect.y + 18, rect.w - 48, 120), 0.2, 2.9, 26)
            for ang in (-0.5, 0.0, 0.5):
                pygame.draw.line(self.screen, C_GREEN, (cx - 18, cy + 4), (cx - 18 + int(math.cos(ang - 0.2) * 75), cy + 4 + int(math.sin(ang - 0.2) * 55)), 1)
            _draw_car(self.screen, cx - 18, cy + 4, -0.2, C_CYAN, highlight=True, scale=1.35)
            pygame.draw.circle(self.screen, (238, 92, 42), (cx + 72, cy - 8), 8)
            pygame.draw.circle(self.screen, (248, 250, 252), (cx + 72, cy - 8), 5, 2)
        elif page_key == "evolve":
            # Stylized mini neural network topology
            cols = [rect.x + 56, cx, rect.right - 56]
            counts = [4, 5, 3]
            pts = []
            for lx, cnt in zip(cols, counts):
                col_pts = [(lx, rect.y + 22 + int((rect.h - 44) * i / max(1, cnt - 1))) for i in range(cnt)]
                pts.append(col_pts)
            for l in range(2):
                for i, p1 in enumerate(pts[l]):
                    for j, p2 in enumerate(pts[l + 1]):
                        if (i + j + l) % 2 == 0:
                            col = C_ORANGE if (i + j) % 3 != 0 else C_CYAN
                            pygame.draw.line(self.screen, col, p1, p2, 1)
            for col_pts in pts:
                for px, py in col_pts:
                    pygame.draw.circle(self.screen, accent, (px, py), 5)
                    pygame.draw.circle(self.screen, C_TEXT, (px, py), 5, 1)
        else:
            # Dual cars racing side by side
            pygame.draw.line(self.screen, (48, 56, 74), (rect.x + 20, cy - 28), (rect.right - 20, cy - 28), 2)
            pygame.draw.line(self.screen, (48, 56, 74), (rect.x + 20, cy + 28), (rect.right - 20, cy + 28), 2)
            pygame.draw.line(self.screen, C_CYAN, (rect.x + 36, cy - 12), (cx + 22, cy - 12), 2)
            pygame.draw.line(self.screen, C_GOLD, (rect.x + 36, cy + 14), (cx - 10, cy + 14), 2)
            _draw_car(self.screen, cx + 28, cy - 12, 0.0, C_CYAN, highlight=True, scale=1.35)
            _draw_car(self.screen, cx - 4, cy + 14, 0.0, C_GOLD, highlight=True, scale=1.35)
            vs = self.font_lg.render("VS", True, C_TEXT)
            self.screen.blit(vs, (rect.right - 52, cy - vs.get_height() // 2))

    def _draw_header(self) -> None:
        pygame.draw.rect(self.screen, C_PANEL, (0, 0, WIN_W, 56))
        pygame.draw.line(self.screen, C_BORDER, (0, 56), (WIN_W, 56), 1)

        title = self.font_lg.render("NEURORACER", True, C_CYAN)
        sub = self.font_xs.render("點擊返回大廳", True, C_MUTED)
        self.screen.blit(title, (16, 10))
        self.screen.blit(sub, (16, 32))

        mx, my = pygame.mouse.get_pos()
        for btn in self.buttons:
            hovered = btn.rect.collidepoint(mx, my)
            if btn.active:
                bg = _lerp_color(C_PANEL_ALT, btn.accent, 0.30)
                border = btn.accent
                fg = C_TEXT
            elif hovered:
                bg = (33, 44, 66)
                border = btn.accent
                fg = C_TEXT
            else:
                bg = C_PANEL_ALT
                border = C_BORDER
                fg = C_MUTED
            pygame.draw.rect(self.screen, bg, btn.rect, border_radius=6)
            pygame.draw.rect(self.screen, border, btn.rect, 1, border_radius=6)
            txt = self.font_sm.render(btn.label, True, fg)
            self.screen.blit(
                txt,
                (
                    btn.rect.centerx - txt.get_width() // 2,
                    btn.rect.centery - txt.get_height() // 2,
                ),
            )

    def _draw_rays(self, surf: pygame.Surface, game: RacerGame) -> None:
        ox, oy = game.x, game.y
        for norm_d, hx, hy in game.rays:
            if norm_d < 0.25:
                col = C_RED
            elif norm_d < 0.55:
                col = C_ORANGE
            else:
                col = C_GREEN
            pygame.draw.line(surf, col, (ox, oy), (hx, hy), 1)
            pygame.draw.circle(surf, col, (int(hx), int(hy)), 3)

    def _draw_gamepad(
        self,
        surf: pygame.Surface,
        outs: tuple[bool, bool, bool, bool],
        label: str,
    ) -> None:
        left, right, gas, brake = outs
        box = pygame.Rect(14, WORLD_H - 74, 218, 60)
        overlay = pygame.Surface((box.w, box.h), pygame.SRCALPHA)
        pygame.draw.rect(overlay, (12, 16, 26, 212), (0, 0, box.w, box.h), border_radius=8)
        pygame.draw.rect(overlay, (*C_BORDER, 220), (0, 0, box.w, box.h), 1, border_radius=8)
        surf.blit(overlay, box.topleft)

        hdr = self.font_xs.render(label, True, C_MUTED)
        surf.blit(hdr, (box.x + 10, box.y + 5))

        keys_spec = [
            ("◀", left, C_CYAN, box.x + 10),
            ("▶", right, C_CYAN, box.x + 58),
            ("油門", gas, C_GREEN, box.x + 108),
            ("煞車", brake, C_RED, box.x + 162),
        ]
        for txt_lbl, pressed, col, kx in keys_spec:
            r = pygame.Rect(kx, box.y + 24, 46, 26)
            bg = col if pressed else (28, 36, 52)
            fg = (12, 16, 24) if pressed else C_MUTED
            pygame.draw.rect(surf, bg, r, border_radius=5)
            pygame.draw.rect(surf, col if pressed else C_BORDER, r, 1, border_radius=5)
            t = self.font_xs.render(txt_lbl, True, fg)
            surf.blit(t, (r.centerx - t.get_width() // 2, r.centery - t.get_height() // 2))

    def _draw_countdown(self, surf: pygame.Surface, frames_left: int) -> None:
        if frames_left <= 0:
            return
        sec = (frames_left - 1) // 40 + 1  # 3 -> 2 -> 1
        col = C_RED if sec == 3 else (C_ORANGE if sec == 2 else C_GREEN)
        overlay = pygame.Surface((150, 150), pygame.SRCALPHA)
        pygame.draw.circle(overlay, (12, 18, 30, 220), (75, 75), 68)
        pygame.draw.circle(overlay, (*col, 255), (75, 75), 68, 4)
        num = self.font_big_num.render(str(sec), True, col)
        overlay.blit(num, (75 - num.get_width() // 2, 75 - num.get_height() // 2))
        surf.blit(overlay, (WORLD_W // 2 - 75, WORLD_H // 2 - 75))

    def _draw_notice_banner(self, surf: pygame.Surface) -> None:
        """Render the floating top-center Chinese status notification inside the arena."""
        if self.notice is None or self.notice.timer <= 0:
            return
        n = self.notice
        fade = min(1.0, n.timer / 30.0)
        bg_alpha = int(228 * fade)
        fg_alpha = int(255 * fade)

        t_main = self.font_lg.render(n.title, True, n.accent)
        t_det = self.font_sm.render(n.detail, True, C_TEXT) if n.detail else None

        bw = max(t_main.get_width(), t_det.get_width() if t_det else 0) + 46
        bw = min(WORLD_W - 32, max(280, bw))
        bh = 62 if t_det else 40
        bx = (WORLD_W - bw) // 2
        by = 54

        card = pygame.Surface((bw, bh), pygame.SRCALPHA)
        pygame.draw.rect(card, (12, 18, 30, bg_alpha), (0, 0, bw, bh), border_radius=10)
        pygame.draw.rect(card, (*n.accent, fg_alpha), (0, 0, bw, bh), 2, border_radius=10)
        pygame.draw.rect(card, (*n.accent, fg_alpha), (0, 8, 5, bh - 16), border_radius=3)

        t_main.set_alpha(fg_alpha)
        card.blit(t_main, ((bw - t_main.get_width()) // 2, 9))
        if t_det is not None:
            t_det.set_alpha(fg_alpha)
            card.blit(t_det, ((bw - t_det.get_width()) // 2, 35))
        surf.blit(card, (bx, by))

    def _draw_solo_result_card(self, surf: pygame.Surface) -> None:
        assert self.solo_game is not None
        g = self.solo_game
        lap = g.lap_time_sec()
        if g.won:
            headline = "完賽！刷新個人最佳紀錄！" if self.solo_new_pb else "單人試玩完賽！"
            accent = C_GREEN
        else:
            headline = "撞牆或撞到路障（挑戰失敗）"
            accent = C_RED

        cw, ch = 460, 226
        cx, cy = (WORLD_W - cw) // 2, (WORLD_H - ch) // 2
        card = pygame.Surface((cw, ch), pygame.SRCALPHA)
        pygame.draw.rect(card, (11, 16, 28, 242), (0, 0, cw, ch), border_radius=12)
        pygame.draw.rect(card, (*accent, 255), (0, 0, cw, ch), 2, border_radius=12)

        t_h = self.font_title.render(headline, True, accent)
        card.blit(t_h, ((cw - t_h.get_width()) // 2, 18))

        pb = self.solo_pb.get(self.track_id)
        pb_str = f"{pb:.2f}s" if pb is not None else "尚無紀錄"
        rows = [
            f"賽道名稱：{self.track.name}",
            f"本次成績：{f'{lap:.2f}s' if lap is not None else f'進度 {g.progress() * 100:.1f}%'}",
            f"平均車速：{g.avg_speed():.2f} / {MAX_SPEED:.1f}   ｜   個人最佳：{pb_str}",
        ]
        ry = 60
        for line in rows:
            t = self.font_sm.render(line, True, C_TEXT)
            card.blit(t, ((cw - t.get_width()) // 2, ry))
            ry += 26

        pygame.draw.line(card, C_BORDER, (24, 146), (cw - 24, 146), 1)
        surf.blit(card, (cx, cy))

        # Clickable action buttons (stored in window coordinates for mouse clicks)
        btn_y = cy + 162
        btn_h = 42
        btn_w = 188
        gap = 20
        bx1 = cx + (cw - (btn_w * 2 + gap)) // 2
        bx2 = bx1 + btn_w + gap
        specs = [
            (pygame.Rect(bx1, btn_y, btn_w, btn_h), "重新開始 (R)", "reset", C_CYAN),
            (pygame.Rect(bx2, btn_y, btn_w, btn_h), "回到大廳 (Esc)", "page_home", C_MUTED),
        ]
        mx, my = pygame.mouse.get_pos()
        for local_r, lbl, act, col in specs:
            win_r = pygame.Rect(ARENA_RECT.x + local_r.x, ARENA_RECT.y + local_r.y, local_r.w, local_r.h)
            self.overlay_buttons.append(Button(win_r, lbl, act, accent=col))
            hovered = win_r.collidepoint(mx, my)
            bg = col if hovered else _lerp_color(C_PANEL_ALT, col, 0.25)
            fg = (10, 14, 22) if hovered else C_TEXT
            pygame.draw.rect(surf, bg, local_r, border_radius=8)
            pygame.draw.rect(surf, col, local_r, 2 if hovered else 1, border_radius=8)
            t = self.font_md.render(lbl, True, fg)
            surf.blit(t, (local_r.centerx - t.get_width() // 2, local_r.centery - t.get_height() // 2))

    def _draw_race_result_card(self, surf: pygame.Surface) -> None:
        assert self.human_game is not None and self.ghost_game is not None
        hg, gg = self.human_game, self.ghost_game
        h_lap, g_lap = hg.lap_time_sec(), gg.lap_time_sec()

        if hg.won and (not gg.won or (h_lap is not None and g_lap is not None and h_lap <= g_lap)):
            headline = "你贏了！擊敗 AI 冠軍！"
            accent = C_GREEN
        elif gg.won:
            headline = "AI 冠軍獲勝！"
            accent = C_GOLD
        else:
            leader = "你" if hg.progress() >= gg.progress() else "AI 冠軍"
            headline = f"雙方撞車（領先者：{leader}）"
            accent = C_ORANGE

        cw, ch = 496, 246
        cx, cy = (WORLD_W - cw) // 2, (WORLD_H - ch) // 2

        card = pygame.Surface((cw, ch), pygame.SRCALPHA)
        pygame.draw.rect(card, (11, 16, 28, 242), (0, 0, cw, ch), border_radius=12)
        pygame.draw.rect(card, (*accent, 255), (0, 0, cw, ch), 2, border_radius=12)

        t_head = self.font_title.render(headline, True, accent)
        card.blit(t_head, ((cw - t_head.get_width()) // 2, 16))

        if h_lap is not None and g_lap is not None:
            diff = h_lap - g_lap
            margin_str = f"差距：比 AI 快了 {abs(diff):.2f} 秒" if diff <= 0 else f"差距：落後 AI +{diff:.2f} 秒"
            t_m = self.font_sm.render(margin_str, True, C_TEXT)
        else:
            t_m = self.font_sm.render(f"目前戰績：你 {self.race_human_wins} 勝 ： AI {self.race_ai_wins} 勝", True, C_MUTED)
        card.blit(t_m, ((cw - t_m.get_width()) // 2, 46))

        pygame.draw.line(card, C_BORDER, (24, 70), (cw - 24, 70), 1)

        cols = [
            (
                "玩家（你）",
                C_CYAN,
                f"{h_lap:.2f}s" if h_lap is not None else "撞車出局",
                f"{hg.progress() * 100:.1f}%",
                f"{hg.avg_speed():.2f}",
                38,
            ),
            (
                f"AI 冠軍（第 {self.evo.champion_gen or self.evo.generation} 代）",
                C_GOLD,
                f"{g_lap:.2f}s" if g_lap is not None else "撞車出局",
                f"{gg.progress() * 100:.1f}%",
                f"{gg.avg_speed():.2f}",
                cw // 2 + 20,
            ),
        ]
        for label, col, lap_s, prog_s, spd_s, x0 in cols:
            card.blit(self.font_md.render(label, True, col), (x0, 80))
            card.blit(self.font_sm.render(f"完賽圈速：{lap_s}", True, C_TEXT), (x0, 106))
            card.blit(self.font_sm.render(f"賽道進度：{prog_s}", True, C_TEXT), (x0, 126))
            card.blit(self.font_sm.render(f"平均車速：{spd_s}", True, C_TEXT), (x0, 146))

        pygame.draw.line(card, C_BORDER, (cw // 2, 78), (cw // 2, 166), 1)
        pygame.draw.line(card, C_BORDER, (24, 174), (cw - 24, 174), 1)
        surf.blit(card, (cx, cy))

        # Clickable action buttons
        btn_y = cy + 188
        btn_h = 42
        btn_w = 200
        gap = 20
        bx1 = cx + (cw - (btn_w * 2 + gap)) // 2
        bx2 = bx1 + btn_w + gap
        specs = [
            (pygame.Rect(bx1, btn_y, btn_w, btn_h), "再比一場 (R)", "reset", C_GOLD),
            (pygame.Rect(bx2, btn_y, btn_w, btn_h), "回到大廳 (Esc)", "page_home", C_MUTED),
        ]
        mx, my = pygame.mouse.get_pos()
        for local_r, lbl, act, col in specs:
            win_r = pygame.Rect(ARENA_RECT.x + local_r.x, ARENA_RECT.y + local_r.y, local_r.w, local_r.h)
            self.overlay_buttons.append(Button(win_r, lbl, act, accent=col))
            hovered = win_r.collidepoint(mx, my)
            bg = col if hovered else _lerp_color(C_PANEL_ALT, col, 0.25)
            fg = (10, 14, 22) if hovered else C_TEXT
            pygame.draw.rect(surf, bg, local_r, border_radius=8)
            pygame.draw.rect(surf, col, local_r, 2 if hovered else 1, border_radius=8)
            t = self.font_md.render(lbl, True, fg)
            surf.blit(t, (local_r.centerx - t.get_width() // 2, local_r.centery - t.get_height() // 2))

    def _draw_quick_crash_bar(self, surf: pygame.Surface) -> None:
        """Immediate Restart / Home buttons when player crashes while AI is still driving."""
        bw, bh = 376, 86
        bx = (WORLD_W - bw) // 2
        by = WORLD_H - bh - 20
        card = pygame.Surface((bw, bh), pygame.SRCALPHA)
        pygame.draw.rect(card, (12, 16, 28, 232), (0, 0, bw, bh), border_radius=10)
        pygame.draw.rect(card, (*C_RED, 240), (0, 0, bw, bh), 2, border_radius=10)
        msg = self.font_sm.render("你撞車出局了！（AI 仍在行駛中）", True, C_RED)
        card.blit(msg, ((bw - msg.get_width()) // 2, 10))
        surf.blit(card, (bx, by))

        btn_y = by + 36
        btn_h = 36
        btn_w = 160
        gap = 16
        x1 = bx + (bw - (btn_w * 2 + gap)) // 2
        x2 = x1 + btn_w + gap
        mx, my = pygame.mouse.get_pos()
        for local_r, lbl, act, col in (
            (pygame.Rect(x1, btn_y, btn_w, btn_h), "立即重賽 (R)", "reset", C_GOLD),
            (pygame.Rect(x2, btn_y, btn_w, btn_h), "回到大廳 (Esc)", "page_home", C_MUTED),
        ):
            win_r = pygame.Rect(ARENA_RECT.x + local_r.x, ARENA_RECT.y + local_r.y, local_r.w, local_r.h)
            self.overlay_buttons.append(Button(win_r, lbl, act, accent=col))
            hovered = win_r.collidepoint(mx, my)
            bg = col if hovered else _lerp_color(C_PANEL_ALT, col, 0.25)
            fg = (10, 14, 22) if hovered else C_TEXT
            pygame.draw.rect(surf, bg, local_r, border_radius=7)
            pygame.draw.rect(surf, col, local_r, 2 if hovered else 1, border_radius=7)
            t = self.font_sm.render(lbl, True, fg)
            surf.blit(t, (local_r.centerx - t.get_width() // 2, local_r.centery - t.get_height() // 2))

    def _draw_arena(self) -> None:
        self.overlay_buttons = []
        arena_surf = self.track_surf.copy()

        # --- Page 1: Solo Play ---
        if self.page == "solo":
            assert self.solo_game is not None
            sg = self.solo_game
            if self.show_rays and sg.alive:
                self._draw_rays(arena_surf, sg)
            if len(sg.trail) > 2:
                pygame.draw.lines(arena_surf, (40, 160, 215), False, sg.trail, 2)
            _draw_car(arena_surf, sg.x, sg.y, sg.angle, C_CYAN, highlight=True, braking=self.solo_outs[3], scale=1.08)
            self._draw_gamepad(arena_surf, self.solo_outs, "你的操控 (WASD / 方向鍵)")

            # Top Solo HUD
            hud = pygame.Surface((WORLD_W - 28, 34), pygame.SRCALPHA)
            pygame.draw.rect(hud, (12, 16, 26, 218), (0, 0, WORLD_W - 28, 34), border_radius=7)
            arena_surf.blit(hud, (14, 12))
            pb = self.solo_pb.get(self.track_id)
            pb_s = f"{pb:.2f}s" if pb is not None else "--"
            stats = [
                ("單人試玩", C_CYAN),
                (f"計時 {sg.frame / FPS:5.2f}s", C_TEXT),
                (f"進度 {sg.progress() * 100:5.1f}%", C_GREEN),
                (f"時速 {sg.speed / MAX_SPEED * 220:3.0f} km/h", C_ORANGE),
                (f"個人最佳 {pb_s}", C_GOLD),
            ]
            sx = 26
            for text_s, col in stats:
                t = self.font_md.render(text_s, True, col)
                arena_surf.blit(t, (sx, 20))
                sx += t.get_width() + 26

            self._draw_countdown(arena_surf, self.solo_countdown)
            if sg.won or not sg.alive:
                self._draw_solo_result_card(arena_surf)

        # --- Page 3: Human vs AI Race ---
        elif self.page == "race":
            assert self.human_game is not None and self.ghost_game is not None
            if self.show_rays and self.ghost_game.alive:
                self._draw_rays(arena_surf, self.ghost_game)
            if len(self.ghost_game.trail) > 2:
                pygame.draw.lines(arena_surf, (170, 140, 35), False, self.ghost_game.trail, 2)
            _draw_car(
                arena_surf,
                self.ghost_game.x,
                self.ghost_game.y,
                self.ghost_game.angle,
                C_GOLD,
                alpha=190,
                braking=self.ghost_outs[3],
            )
            if len(self.human_game.trail) > 2:
                pygame.draw.lines(arena_surf, (40, 160, 215), False, self.human_game.trail, 2)
            _draw_car(
                arena_surf,
                self.human_game.x,
                self.human_game.y,
                self.human_game.angle,
                C_CYAN,
                highlight=True,
                braking=self.human_outs[3],
                scale=1.08,
            )
            self._draw_gamepad(arena_surf, self.human_outs, "你的操控 (WASD / 方向鍵)")

            banner = pygame.Surface((WORLD_W - 28, 36), pygame.SRCALPHA)
            pygame.draw.rect(banner, (12, 16, 26, 218), (0, 0, WORLD_W - 28, 36), border_radius=7)
            arena_surf.blit(banner, (14, 12))

            h_prog = self.human_game.progress() * 100.0
            g_prog = self.ghost_game.progress() * 100.0
            h_state = (
                f"完賽 {self.human_game.lap_time_sec():.2f}s"
                if self.human_game.won
                else ("撞車 (按R重賽)" if not self.human_game.alive else f"{h_prog:5.1f}%")
            )
            g_state = (
                f"完賽 {self.ghost_game.lap_time_sec():.2f}s"
                if self.ghost_game.won
                else ("撞車出局" if not self.ghost_game.alive else f"{g_prog:5.1f}%")
            )
            t1 = self.font_md.render(f"你：{h_state}", True, C_CYAN)
            t2 = self.font_md.render(
                f"AI 冠軍（第 {self.evo.champion_gen or self.evo.generation} 代）：{g_state}",
                True,
                C_GOLD,
            )
            arena_surf.blit(t1, (26, 21))
            arena_surf.blit(t2, (WORLD_W - t2.get_width() - 26, 21))

            self._draw_countdown(arena_surf, self.race_countdown)
            h_done = self.human_game.won or not self.human_game.alive
            g_done = self.ghost_game.won or not self.ghost_game.alive
            if h_done and g_done:
                self._draw_race_result_card(arena_surf)
            elif not self.human_game.alive and self.ghost_game.alive:
                # Even while AI is still driving, show quick Restart / Home buttons after player crashes!
                self._draw_quick_crash_bar(arena_surf)

        # --- Page 2: AI Evolution ---
        else:
            focus_idx = self._focused_index()
            for i, g in enumerate(self.evo.games):
                if i == focus_idx:
                    continue
                col = _hsl_to_rgb(self.evo.hues[i])
                if g.alive or g.won:
                    _draw_car(arena_surf, g.x, g.y, g.angle, col, alpha=110)
                else:
                    pygame.draw.circle(arena_surf, (95, 55, 62), (int(g.x), int(g.y)), 2)

            fg = self.evo.games[focus_idx]
            f_col = C_GOLD if self.evo.origin[focus_idx] == "elite" else _hsl_to_rgb(self.evo.hues[focus_idx], 0.9, 0.62)
            if len(fg.trail) > 2:
                pygame.draw.lines(arena_surf, _lerp_color(f_col, C_BG, 0.45), False, fg.trail, 2)
            if self.show_rays:
                self._draw_rays(arena_surf, fg)
            _draw_car(
                arena_surf,
                fg.x,
                fg.y,
                fg.angle,
                f_col,
                highlight=True,
                braking=self.evo.outs[focus_idx][3],
                scale=1.08,
            )
            self._draw_gamepad(arena_surf, self.evo.outs[focus_idx], f"AI #{focus_idx + 1:02d} 即時輸出")

            hud = pygame.Surface((WORLD_W - 28, 34), pygame.SRCALPHA)
            pygame.draw.rect(hud, (12, 16, 26, 218), (0, 0, WORLD_W - 28, 34), border_radius=7)
            arena_surf.blit(hud, (14, 12))

            mut_pct = self.evo.mutation_rate * 100.0
            lap_str = f"{self.evo.best_lap_ever:.2f}s" if self.evo.best_lap_ever is not None else "--"
            stats = [
                (f"第 {self.evo.generation} 代", C_CYAN),
                (f"存活 {self.evo.alive_count()}/{self.evo.size}", C_GREEN),
                (f"完賽 {self.evo.win_count()}", C_GOLD if self.evo.win_count() > 0 else C_MUTED),
                (f"最高分 {self.evo.best_ever:.0f}", C_TEXT),
                (f"最快圈 {lap_str}", C_GOLD if self.evo.best_lap_ever else C_MUTED),
                (
                    f"突變 {mut_pct:.1f}%" + (" ↑加速" if self.evo.stagnation >= 2 else ""),
                    C_ORANGE if self.evo.stagnation >= 2 else C_MUTED,
                ),
            ]
            sx = 24
            for text_s, col in stats:
                surf_t = self.font_md.render(text_s, True, col)
                arena_surf.blit(surf_t, (sx, 20))
                sx += surf_t.get_width() + 22

        # Draw active status notification banner on top of arena
        self._draw_notice_banner(arena_surf)

        self.screen.blit(arena_surf, ARENA_RECT.topleft)
        pygame.draw.rect(self.screen, C_BORDER, ARENA_RECT, 1, border_radius=6)

    def _draw_solo_right_panels(self) -> None:
        assert self.solo_game is not None
        sg = self.solo_game

        # Top Right: Live Telemetry & Proximity Sensors
        pygame.draw.rect(self.screen, C_PANEL, BRAIN_RECT, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, BRAIN_RECT, 1, border_radius=8)
        self.screen.blit(self.font_md.render("單人駕駛即時儀表與雷射感測", True, C_TEXT), (BRAIN_RECT.x + 14, BRAIN_RECT.y + 12))

        # Speed bar
        spd_ratio = sg.speed / MAX_SPEED
        self.screen.blit(self.font_sm.render(f"目前車速：{spd_ratio * 220:5.1f} km/h", True, C_CYAN), (BRAIN_RECT.x + 16, BRAIN_RECT.y + 44))
        bar_bg = pygame.Rect(BRAIN_RECT.x + 16, BRAIN_RECT.y + 66, BRAIN_RECT.w - 32, 14)
        pygame.draw.rect(self.screen, (26, 34, 50), bar_bg, border_radius=5)
        pygame.draw.rect(self.screen, C_CYAN, (bar_bg.x, bar_bg.y, int(bar_bg.w * spd_ratio), bar_bg.h), border_radius=5)

        # Progress bar
        prog = sg.progress()
        self.screen.blit(self.font_sm.render(f"賽道完成度：{prog * 100:5.1f}%", True, C_GREEN), (BRAIN_RECT.x + 16, BRAIN_RECT.y + 92))
        p_bg = pygame.Rect(BRAIN_RECT.x + 16, BRAIN_RECT.y + 114, BRAIN_RECT.w - 32, 14)
        pygame.draw.rect(self.screen, (26, 34, 50), p_bg, border_radius=5)
        pygame.draw.rect(self.screen, C_GREEN, (p_bg.x, p_bg.y, int(p_bg.w * prog), p_bg.h), border_radius=5)

        # 7 Raycast Proximity Bars (shows what the AI sees!)
        self.screen.blit(self.font_sm.render("7 方向雷射距離（AI 同款感測器）：", True, C_MUTED), (BRAIN_RECT.x + 16, BRAIN_RECT.y + 146))
        ray_labels = ("左90°", "左60°", "左30°", "正前", "右30°", "右60°", "右90°")
        ry = BRAIN_RECT.y + 172
        for i, lbl in enumerate(ray_labels):
            d = sg.rays[i][0]
            col = C_RED if d < 0.25 else (C_ORANGE if d < 0.55 else C_GREEN)
            self.screen.blit(self.font_xs.render(lbl, True, C_MUTED), (BRAIN_RECT.x + 18, ry))
            r_bg = pygame.Rect(BRAIN_RECT.x + 68, ry + 2, BRAIN_RECT.w - 138, 12)
            pygame.draw.rect(self.screen, (24, 32, 46), r_bg, border_radius=4)
            pygame.draw.rect(self.screen, col, (r_bg.x, r_bg.y, max(2, int(r_bg.w * d)), r_bg.h), border_radius=4)
            self.screen.blit(self.font_xs.render(f"{int(d * 100):3d}%", True, col), (r_bg.right + 10, ry))
            ry += 24

        # Bottom Right: Personal History & Controls
        pygame.draw.rect(self.screen, C_PANEL, CHART_RECT, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, CHART_RECT, 1, border_radius=8)
        self.screen.blit(self.font_md.render("近期挑戰紀錄", True, C_TEXT), (CHART_RECT.x + 14, CHART_RECT.y + 10))
        pb = self.solo_pb.get(self.track_id)
        pb_txt = self.font_xs.render(f"最佳紀錄：{f'{pb:.2f}s' if pb else '--'}", True, C_GOLD)
        self.screen.blit(pb_txt, (CHART_RECT.right - pb_txt.get_width() - 14, CHART_RECT.y + 12))

        if not self.solo_runs:
            empty = self.font_sm.render("跑完一圈或結束後將顯示個人紀錄...", True, C_MUTED)
            self.screen.blit(empty, (CHART_RECT.x + 18, CHART_RECT.y + 52))
        else:
            hy = CHART_RECT.y + 40
            for idx, (st, val, spd) in enumerate(self.solo_runs[:6]):
                col = C_GREEN if st == "完賽" else C_RED
                line = f"#{idx + 1}  [{st}]  成績：{val:<8s}  平均車速：{spd:.2f}"
                self.screen.blit(self.font_sm.render(line, True, col), (CHART_RECT.x + 18, hy))
                hy += 25

        tip = self.font_xs.render("快捷鍵：WASD/方向鍵 駕駛 ｜ Space 煞車 ｜ R 重新起跑 ｜ V 開關感測線", True, C_MUTED)
        self.screen.blit(tip, (CHART_RECT.x + 14, CHART_RECT.bottom - 22))

    def _draw_race_telemetry_panel(self) -> None:
        assert self.human_game is not None and self.ghost_game is not None
        pygame.draw.rect(self.screen, C_PANEL, CHART_RECT, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, CHART_RECT, 1, border_radius=8)

        self.screen.blit(self.font_md.render("人機即時戰況對比", True, C_TEXT), (CHART_RECT.x + 14, CHART_RECT.y + 10))
        score = self.font_sm.render(f"累計戰績  你 {self.race_human_wins} : {self.race_ai_wins} AI", True, C_GOLD)
        self.screen.blit(score, (CHART_RECT.right - score.get_width() - 14, CHART_RECT.y + 11))

        hp = self.human_game.progress()
        gp = self.ghost_game.progress()

        # Player bar
        self.screen.blit(self.font_sm.render(f"玩家進度：{hp * 100:5.1f}%  （車速 {self.human_game.speed / MAX_SPEED * 220:3.0f} km/h）", True, C_CYAN), (CHART_RECT.x + 16, CHART_RECT.y + 46))
        r1 = pygame.Rect(CHART_RECT.x + 16, CHART_RECT.y + 68, CHART_RECT.w - 32, 16)
        pygame.draw.rect(self.screen, (24, 32, 46), r1, border_radius=5)
        pygame.draw.rect(self.screen, C_CYAN, (r1.x, r1.y, int(r1.w * hp), r1.h), border_radius=5)

        # AI bar
        self.screen.blit(self.font_sm.render(f"AI 進度：{gp * 100:5.1f}%  （車速 {self.ghost_game.speed / MAX_SPEED * 220:3.0f} km/h）", True, C_GOLD), (CHART_RECT.x + 16, CHART_RECT.y + 100))
        r2 = pygame.Rect(CHART_RECT.x + 16, CHART_RECT.y + 122, CHART_RECT.w - 32, 16)
        pygame.draw.rect(self.screen, (24, 32, 46), r2, border_radius=5)
        pygame.draw.rect(self.screen, C_GOLD, (r2.x, r2.y, int(r2.w * gp), r2.h), border_radius=5)

        diff_pct = (hp - gp) * 100.0
        if abs(diff_pct) < 0.8:
            d_txt, d_col = "雙方並駕齊驅！", C_TEXT
        elif diff_pct > 0:
            d_txt, d_col = f"目前由你領先 +{diff_pct:.1f}%", C_GREEN
        else:
            d_txt, d_col = f"AI 冠軍領先 +{abs(diff_pct):.1f}%", C_ORANGE
        self.screen.blit(self.font_md.render(d_txt, True, d_col), (CHART_RECT.x + 16, CHART_RECT.y + 158))

        hint = self.font_xs.render("提示：對手太弱可點上方「快速訓練AI(+20代)」，或按 R 重新開跑", True, C_MUTED)
        self.screen.blit(hint, (CHART_RECT.x + 16, CHART_RECT.bottom - 22))

    def _draw_brain_panel(self) -> None:
        pygame.draw.rect(self.screen, C_PANEL, BRAIN_RECT, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, BRAIN_RECT, 1, border_radius=8)

        if self.page == "race" and self.ghost_genome is not None:
            genome = self.ghost_genome
            acts = self.ghost_acts
            badge = f"AI 冠軍（第 {self.evo.champion_gen or self.evo.generation} 代）"
            badge_col = C_GOLD
        else:
            idx = self._focused_index()
            genome = self.evo.pop[idx]
            acts = self.evo.acts[idx]
            origin_map = {"elite": "菁英", "child": "子代", "new": "新移民"}
            origin = self.evo.origin[idx]
            badge = f"#{idx + 1:02d} {origin_map.get(origin, origin)}"
            badge_col = C_GOLD if origin == "elite" else (C_MAGENTA if origin == "new" else C_CYAN)

        hdr = self.font_md.render("即時神經網路", True, C_TEXT)
        self.screen.blit(hdr, (BRAIN_RECT.x + 14, BRAIN_RECT.y + 11))

        b_txt = self.font_sm.render(badge, True, badge_col)
        self.screen.blit(b_txt, (BRAIN_RECT.x + 112, BRAIN_RECT.y + 12))

        syn_txt = self.font_xs.render(f"連線 {genome.active_count()}/{genome.total_count()}", True, C_MUTED)
        self.screen.blit(syn_txt, (BRAIN_RECT.x + 258, BRAIN_RECT.y + 13))

        if self.page == "evolve" and self.pinned_idx is not None:
            pygame.draw.rect(self.screen, (36, 52, 78), self.follow_btn, border_radius=5)
            pygame.draw.rect(self.screen, C_CYAN, self.follow_btn, 1, border_radius=5)
            ft = self.font_xs.render("追蹤領先者", True, C_CYAN)
            self.screen.blit(
                ft,
                (
                    self.follow_btn.centerx - ft.get_width() // 2,
                    self.follow_btn.centery - ft.get_height() // 2,
                ),
            )

        edge_surf = pygame.Surface((BRAIN_RECT.w, BRAIN_RECT.h), pygame.SRCALPHA)
        ox, oy = BRAIN_RECT.x, BRAIN_RECT.y

        for l_idx in range(len(genome.w)):
            w = genome.w[l_idx]
            m = genome.m[l_idx]
            prev_act = acts[l_idx]
            src_pts = self.node_positions[l_idx]
            dst_pts = self.node_positions[l_idx + 1]
            n_out, n_in = w.shape
            for o in range(n_out):
                x2, y2 = dst_pts[o][0] - ox, dst_pts[o][1] - oy
                for i in range(n_in):
                    if not m[o, i]:
                        continue
                    weight = float(w[o, i])
                    sig = abs(weight * float(prev_act[i]))
                    strength = min(1.0, abs(weight) / 2.6)
                    alpha = int(28 + 150 * min(1.0, strength * 0.6 + sig * 0.5))
                    col = (251, 146, 60, alpha) if weight >= 0.0 else (56, 189, 248, alpha)
                    width = 2 if sig > 0.75 else 1
                    x1, y1 = src_pts[i][0] - ox, src_pts[i][1] - oy
                    pygame.draw.line(edge_surf, col, (x1, y1), (x2, y2), width)

                    if sig > 0.65:
                        t = (self.pulse_phase + ((l_idx * 7 + o * 3 + i) % 10) * 0.1) % 1.0
                        px = x1 + (x2 - x1) * t
                        py = y1 + (y2 - y1) * t
                        pcol = (255, 220, 150, 210) if weight >= 0 else (160, 232, 255, 210)
                        pygame.draw.circle(edge_surf, pcol, (int(px), int(py)), 2)

        self.screen.blit(edge_surf, BRAIN_RECT.topleft)

        mx, my = pygame.mouse.get_pos()
        hover_info: tuple[int, int, str] | None = None

        for l_idx, pts in enumerate(self.node_positions):
            layer_acts = acts[l_idx]
            radius = 7 if l_idx in (0, len(self.node_positions) - 1) else 6
            for n_idx, (nx, ny) in enumerate(pts):
                val = float(layer_acts[n_idx])
                col = _act_color(val)
                pygame.draw.circle(self.screen, col, (int(nx), int(ny)), radius)
                border_col = C_TEXT if abs(val) > 0.55 else (92, 108, 136)
                pygame.draw.circle(self.screen, border_col, (int(nx), int(ny)), radius, 1)

                if l_idx == 0:
                    lbl = self.font_xs.render(INPUT_NAMES[n_idx], True, C_MUTED)
                    self.screen.blit(lbl, (nx - radius - lbl.get_width() - 6, ny - 6))
                elif l_idx == len(self.node_positions) - 1:
                    active_out = val > 0.0
                    lbl = self.font_xs.render(
                        OUTPUT_NAMES[n_idx], True, C_TEXT if active_out else C_MUTED
                    )
                    self.screen.blit(lbl, (nx + radius + 7, ny - 6))

                if math.hypot(mx - nx, my - ny) <= radius + 4:
                    if l_idx == 0:
                        name = INPUT_NAMES[n_idx]
                    elif l_idx == len(self.node_positions) - 1:
                        name = OUTPUT_NAMES[n_idx]
                    else:
                        name = f"H{l_idx}-{n_idx + 1}"
                    hover_info = (int(nx), int(ny), f"{name}: {val:+.2f}")

        if hover_info is not None:
            hx, hy, text = hover_info
            tip = self.font_xs.render(text, True, C_TEXT)
            tr = pygame.Rect(hx + 10, hy - 22, tip.get_width() + 12, 20)
            if tr.right > BRAIN_RECT.right - 6:
                tr.x = hx - tr.w - 10
            pygame.draw.rect(self.screen, (10, 14, 22), tr, border_radius=4)
            pygame.draw.rect(self.screen, C_CYAN, tr, 1, border_radius=4)
            self.screen.blit(tip, (tr.x + 6, tr.y + 4))

    def _draw_chart_panel(self) -> None:
        pygame.draw.rect(self.screen, C_PANEL, CHART_RECT, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, CHART_RECT, 1, border_radius=8)

        hdr = self.font_md.render("演化適應度曲線", True, C_TEXT)
        self.screen.blit(hdr, (CHART_RECT.x + 14, CHART_RECT.y + 10))

        lx = CHART_RECT.x + 136
        for lbl, col in (("最高", C_CYAN), ("平均", C_LAVENDER), ("完賽", C_GREEN)):
            pygame.draw.circle(self.screen, col, (lx, CHART_RECT.y + 17), 4)
            t = self.font_xs.render(lbl, True, C_MUTED)
            self.screen.blit(t, (lx + 7, CHART_RECT.y + 11))
            lx += t.get_width() + 20

        if self.evo.first_win_gen > 0:
            fw = self.font_xs.render(f"首勝: 第{self.evo.first_win_gen}代", True, C_GOLD)
            self.screen.blit(fw, (CHART_RECT.right - fw.get_width() - 12, CHART_RECT.y + 11))

        plot = pygame.Rect(CHART_RECT.x + 48, CHART_RECT.y + 36, CHART_RECT.w - 64, CHART_RECT.h - 60)
        pygame.draw.rect(self.screen, (13, 17, 26), plot, border_radius=4)

        hist = self.evo.history
        if not hist:
            msg = self.font_sm.render("第 1 代評估中...（按 N 可快轉完本代）", True, C_MUTED)
            self.screen.blit(
                msg,
                (plot.centerx - msg.get_width() // 2, plot.centery - msg.get_height() // 2),
            )
            return

        max_fit = max(1000.0, max(h.best for h in hist) * 1.08)

        for step in range(5):
            frac = step / 4.0
            gy = int(plot.bottom - frac * plot.h)
            pygame.draw.line(self.screen, (26, 33, 48), (plot.left, gy), (plot.right, gy), 1)
            val_txt = self.font_xs.render(f"{int(max_fit * frac)}", True, C_MUTED)
            self.screen.blit(val_txt, (plot.left - val_txt.get_width() - 6, gy - 6))

        n = len(hist)
        best_pts: list[tuple[float, float]] = []
        avg_pts: list[tuple[float, float]] = []
        for idx, entry in enumerate(hist):
            px = plot.left + (plot.w * idx / max(1, n - 1)) if n > 1 else plot.centerx
            py_b = plot.bottom - (entry.best / max_fit) * plot.h
            py_a = plot.bottom - (entry.avg / max_fit) * plot.h
            best_pts.append((px, py_b))
            avg_pts.append((px, py_a))

        if n > 1:
            fill_surf = pygame.Surface((plot.w, plot.h), pygame.SRCALPHA)
            local_poly = [(px - plot.left, py - plot.top) for px, py in best_pts]
            local_poly.extend([(best_pts[-1][0] - plot.left, plot.h), (best_pts[0][0] - plot.left, plot.h)])
            pygame.draw.polygon(fill_surf, (56, 189, 248, 34), local_poly)
            self.screen.blit(fill_surf, plot.topleft)

            pygame.draw.lines(self.screen, C_LAVENDER, False, avg_pts, 2)
            pygame.draw.lines(self.screen, C_CYAN, False, best_pts, 2)
        else:
            pygame.draw.circle(self.screen, C_CYAN, (int(best_pts[0][0]), int(best_pts[0][1])), 4)
            pygame.draw.circle(self.screen, C_LAVENDER, (int(avg_pts[0][0]), int(avg_pts[0][1])), 3)

        for idx, entry in enumerate(hist):
            if entry.wins > 0:
                px, py = best_pts[idx]
                pygame.draw.circle(self.screen, C_GREEN, (int(px), int(py)), 3)

        g_start = self.font_xs.render(f"G{hist[0].gen}", True, C_MUTED)
        g_end = self.font_xs.render(f"G{hist[-1].gen}", True, C_MUTED)
        self.screen.blit(g_start, (plot.left, plot.bottom + 5))
        self.screen.blit(g_end, (plot.right - g_end.get_width(), plot.bottom + 5))

    def _draw_population_strip(self) -> None:
        pygame.draw.rect(self.screen, C_PANEL, POP_RECT, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, POP_RECT, 1, border_radius=8)

        hdr = self.font_md.render(
            f"族群個體狀態（{self.evo.size} 台）— 點擊任一條柱狀圖鎖定檢視其大腦",
            True,
            C_TEXT,
        )
        self.screen.blit(hdr, (POP_RECT.x + 14, POP_RECT.y + 8))

        hints = self.font_xs.render(
            "[Space] 暫停  [N] 下一代  [E] 匯出CSV  [V] 感測線  [1-4] 賽道  [Esc] 返回大廳",
            True,
            C_MUTED,
        )
        self.screen.blit(hints, (POP_RECT.right - hints.get_width() - 14, POP_RECT.y + 10))

        fits = [g.fitness() for g in self.evo.games]
        max_f = max(250.0, max(fits))
        focus_idx = self._focused_index()

        bar_x0 = POP_RECT.x + 12
        bar_w_total = POP_RECT.width - 24
        slot_w = bar_w_total / self.evo.size
        bar_bottom = POP_RECT.bottom - 10
        bar_max_h = 60

        for i, f in enumerate(fits):
            g = self.evo.games[i]
            origin = self.evo.origin[i]
            h = max(4, int((f / max_f) * bar_max_h))
            bx = int(bar_x0 + i * slot_w) + 1
            bw = max(4, int(slot_w) - 2)
            by = bar_bottom - h

            if g.won:
                col = C_GREEN
            elif origin == "elite":
                col = C_GOLD
            elif origin == "new":
                col = C_MAGENTA
            else:
                col = _hsl_to_rgb(self.evo.hues[i], 0.72, 0.54)

            if not g.alive and not g.won:
                col = _lerp_color(col, (22, 27, 38), 0.55)

            pygame.draw.rect(self.screen, col, (bx, by, bw, h), border_radius=2)

            if i == focus_idx:
                pygame.draw.rect(
                    self.screen,
                    C_TEXT,
                    (bx - 1, bar_bottom - bar_max_h - 2, bw + 2, bar_max_h + 3),
                    1,
                    border_radius=2,
                )

    def _draw_event_feed_strip(self) -> None:
        """Bottom live activity feed on Solo Play & Human vs AI pages."""
        pygame.draw.rect(self.screen, C_PANEL, POP_RECT, border_radius=8)
        pygame.draw.rect(self.screen, C_BORDER, POP_RECT, 1, border_radius=8)

        title = "即時狀態播報紀錄（讓你隨時掌握目前系統與賽事進度）"
        self.screen.blit(self.font_md.render(title, True, C_TEXT), (POP_RECT.x + 14, POP_RECT.y + 8))

        esc_hint = self.font_xs.render("[R] 重新開跑  [V] 開關雷射線  [1-4] 切換賽道  [Esc] 返回大廳", True, C_MUTED)
        self.screen.blit(esc_hint, (POP_RECT.right - esc_hint.get_width() - 14, POP_RECT.y + 10))

        ly = POP_RECT.y + 32
        recent = list(reversed(self.event_log[-3:]))
        if not recent:
            self.screen.blit(self.font_sm.render("等待賽事開始...", True, C_MUTED), (POP_RECT.x + 18, ly))
            return
        for idx, (msg, col) in enumerate(recent):
            dot_col = col if idx == 0 else _lerp_color(col, C_MUTED, 0.55)
            txt_col = C_TEXT if idx == 0 else C_MUTED
            pygame.draw.circle(self.screen, dot_col, (POP_RECT.x + 22, ly + 7), 4)
            self.screen.blit(self.font_sm.render(msg, True, txt_col), (POP_RECT.x + 34, ly))
            ly += 22

    def _render_frame(self) -> None:
        if self.page == "home":
            self._draw_home_lobby()
        else:
            self.screen.fill(C_BG)
            self._draw_header()
            self._draw_arena()
            if self.page == "solo":
                self._draw_solo_right_panels()
                self._draw_event_feed_strip()
            elif self.page == "evolve":
                self._draw_brain_panel()
                self._draw_chart_panel()
                self._draw_population_strip()
            elif self.page == "race":
                self._draw_brain_panel()
                self._draw_race_telemetry_panel()
                self._draw_event_feed_strip()
        pygame.display.flip()

    def run(self) -> None:
        running = True
        while running:
            running = self._handle_events()
            self._step_simulation()
            self._render_frame()
            self.clock.tick(FPS)
        pygame.quit()
