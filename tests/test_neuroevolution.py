"""Automated verification of NeuroRacer core, harder tracks/obstacles, CSV/JSON export, and UI."""

from __future__ import annotations

import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from neuroracer.core import NN_LAYERS, RNG, Genome
from neuroracer.evolution import CSV_COLUMNS, Evolution
from neuroracer.game import RacerGame
from neuroracer.track import build_track


def test_rng_determinism() -> None:
    r1, r2 = RNG(12345), RNG(12345)
    seq1 = [r1.next() for _ in range(20)]
    seq2 = [r2.next() for _ in range(20)]
    assert seq1 == seq2
    assert all(0.0 <= x < 1.0 for x in seq1)


def test_genome_forward_crossover_mutate_and_persistence() -> None:
    rng = RNG(99)
    a = Genome.random(NN_LAYERS, rng)
    b = Genome.random(NN_LAYERS, rng)
    obs = np.linspace(-0.5, 0.8, NN_LAYERS[0], dtype=np.float32)

    out_a = a.forward(obs, a.make_acts()).copy()
    assert out_a.shape == (NN_LAYERS[-1],)
    assert np.all(out_a >= -1.0) and np.all(out_a <= 1.0)

    child = Genome.crossover(a, b, rng)
    active_before = child.active_count()
    child.mutate(rng, rate=0.3, sigma=0.35, struct_rate=0.15)
    assert child.total_count() == a.total_count()
    assert active_before > 0

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "champ.json"
        child.save(path, metadata={"gen": 7})
        loaded, meta = Genome.load(path)
        assert meta["gen"] == 7
        out_orig = child.forward(obs, child.make_acts())
        out_loaded = loaded.forward(obs, loaded.make_acts())
        assert np.allclose(out_orig, out_loaded)


def test_tracks_obstacles_sdf_and_export() -> None:
    for tid in range(4):
        tr = build_track(tid, seed=42)
        assert len(tr.obstacles) >= 2
        # Verify obstacles are baked into the SDF (distance <= 0 at obstacle center)
        for ox, oy, _ in tr.obstacles:
            assert tr.wall_distance(ox, oy) <= 0.0

    track = build_track(0, seed=42)
    evo = Evolution(lambda: RacerGame(track), size=40, seed=42)
    for _ in range(8):
        evo.run_current_generation()
        evo.next_generation()

    assert evo.best_ever > evo.history[0].avg
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = evo.export_csv(Path(tmp) / "run.csv")
        json_path = evo.export_summary_json(Path(tmp) / "run_summary.json", extra_meta={"track": track.name})

        with csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 8
        assert tuple(rows[0].keys()) == CSV_COLUMNS

        summary = json.loads(json_path.read_text(encoding="utf-8"))
        assert summary["results"]["generations_completed"] == 8
        assert len(summary["history"]) == 8


def test_pygame_ui_renders_cleanly_offscreen() -> None:
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from neuroracer.ui import NeuroRacerApp

    # 1. Home Lobby
    app = NeuroRacerApp(track_id=0, pop_size=20, seed=42, start_page="home")
    app._render_frame()

    # 2. Page 1: Solo Play (countdown + active + finish result card)
    app._enter_page("solo")
    app._step_simulation()
    app._render_frame()
    assert app.solo_game is not None
    app.solo_countdown = 0
    app.solo_game.alive = False
    app._step_simulation()
    app._render_frame()
    assert len(app.overlay_buttons) == 2
    assert {b.action for b in app.overlay_buttons} == {"reset", "page_home"}

    # 3. Page 2: AI Evolution (live + milestone banner)
    app._enter_page("evolve")
    app._push_notice("首度完賽突破！（第 15 代）", "圈速 8.12s ｜ 已自動存檔冠軍", (52, 211, 153))
    for _ in range(3):
        app._step_simulation()
        app._render_frame()

    # 4. Page 3: Human vs AI Race (crash bar + finish result card)
    app._enter_page("race")
    app._render_frame()
    assert app.human_game is not None and app.ghost_game is not None
    app.race_countdown = 0
    app.human_game.alive = False
    app._step_simulation()
    app._render_frame()
    assert {b.action for b in app.overlay_buttons} == {"reset", "page_home"}
    app.human_game.alive = True
    app.human_game.won = True
    app.human_game.finish_frame = 460
    app.ghost_game.won = True
    app.ghost_game.finish_frame = 485
    app._step_simulation()
    app._render_frame()
    assert {b.action for b in app.overlay_buttons} == {"reset", "page_home"}


if __name__ == "__main__":
    test_rng_determinism()
    test_genome_forward_crossover_mutate_and_persistence()
    test_tracks_obstacles_sdf_and_export()
    test_pygame_ui_renders_cleanly_offscreen()
    print("All NeuroRacer verification tests passed!")
