"""paper_experiments.py — 小論文用實驗批次腳本（不修改原始程式碼，只呼叫既有 API）。

實驗設計
  A 主實驗：Track 1/2/3 × 種子 1–5 × 100 代（族群 60、基礎突變率 0.08）
  B 突變率：Track 1 × 突變率 {0.02, 0.08, 0.20} × 種子 1–5 × 60 代
  C 族群大小：Track 1 × 族群 {20, 60, 120} × 種子 1–5 × 60 代
  D 泛化測試：A 中各冠軍在其他賽道（含 5 條未見過的程序生成賽道）單獨試跑
  E 停滯分析：A 最後一代所有個體的「最遠進度」分布（找出卡關位置）

用法：uv run python experiments/paper_experiments.py
輸出：data/paper/
"""

from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neuroracer.core import Genome
from neuroracer.evolution import Evolution
from neuroracer.game import RacerGame
from neuroracer.track import build_track

OUT = Path(__file__).resolve().parent.parent / "data" / "paper"
SEEDS = (1, 2, 3, 4, 5)


def run_one(job: dict) -> dict:
    exp, tid, seed, gens, pop, mut = (
        job["exp"], job["track"], job["seed"], job["gens"], job["pop"], job["mut"],
    )
    track = build_track(tid - 1, seed=seed)
    evo = Evolution(lambda: RacerGame(track), size=pop, mutation=mut, seed=seed)
    t0 = time.perf_counter()
    final_progress: list[float] = []
    for g in range(gens):
        evo.run_current_generation()
        if g == gens - 1:
            final_progress = [round(game.progress(), 4) for game in evo.games]
        evo.next_generation()
    dt = time.perf_counter() - t0

    tag = f"{exp}_t{tid}_s{seed}_p{pop}_m{mut}"
    run_dir = OUT / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    evo.export_csv(run_dir / f"{tag}.csv")
    champ_path = None
    if evo.champion is not None:
        champ_path = OUT / "champions" / f"{tag}.json"
        champ_path.parent.mkdir(parents=True, exist_ok=True)
        evo.champion.save(champ_path, metadata={"track": tid, "seed": seed})

    best_prog = max(h.best_progress for h in evo.history)
    return {
        "exp": exp, "track": tid, "track_name": track.name, "half_width": track.half_width,
        "obstacles": len(track.obstacles), "seed": seed, "gens": gens, "pop": pop, "mut": mut,
        "elapsed_sec": round(dt, 2),
        "first_win_gen": evo.first_win_gen or None,
        "best_progress_pct": round(best_prog * 100, 2),
        "best_fitness": round(evo.best_ever, 2),
        "champion_gen": evo.champion_gen,
        "best_lap_sec": round(evo.best_lap_ever, 3) if evo.best_lap_ever else None,
        "final_win_rate_pct": round(evo.history[-1].win_rate * 100, 2),
        "final_avg_progress_pct": round(evo.history[-1].avg_progress * 100, 2),
        "final_progress": final_progress,
        "champion_file": champ_path.name if champ_path else None,
        "csv": f"{tag}.csv",
    }


def drive_solo(genome: Genome, tid: int, track_seed: int) -> tuple[float, bool, float | None]:
    """Run a single genome alone on a track; return (progress, finished, lap_sec)."""
    track = build_track(tid - 1, seed=track_seed)
    game = RacerGame(track)
    acts = genome.make_acts()
    obs = np.zeros((genome.layers[0],), dtype=np.float32)
    while game.alive and not game.won:
        game.observe(obs)
        out = genome.forward(obs, acts)
        game.step(out[0] > 0, out[1] > 0, out[2] > 0, out[3] > 0)
    return game.progress(), game.won, game.lap_time_sec()


def generalization(results: list[dict]) -> list[dict]:
    targets = [(1, 1), (2, 1), (3, 1)] + [(4, s) for s in (11, 12, 13, 14, 15)]
    rows = []
    for r in results:
        if r["exp"] != "A" or not r["champion_file"]:
            continue
        genome, _ = Genome.load(OUT / "champions" / r["champion_file"])
        for tid, ts in targets:
            prog, won, lap = drive_solo(genome, tid, ts)
            rows.append({
                "train_track": r["track"], "seed": r["seed"],
                "test_track": tid, "test_track_seed": ts,
                "same_track": tid == r["track"],
                "progress_pct": round(prog * 100, 2), "finished": won,
                "lap_sec": round(lap, 3) if lap else None,
            })
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs: list[dict] = []
    for tid in (1, 2, 3):
        for s in SEEDS:
            jobs.append({"exp": "A", "track": tid, "seed": s, "gens": 100, "pop": 60, "mut": 0.08})
    for mut in (0.02, 0.20):
        for s in SEEDS:
            jobs.append({"exp": "B", "track": 1, "seed": s, "gens": 60, "pop": 60, "mut": mut})
    for pop in (20, 120):
        for s in SEEDS:
            jobs.append({"exp": "C", "track": 1, "seed": s, "gens": 60, "pop": pop, "mut": 0.08})
    # 較重的工作先排，縮短總時間
    jobs.sort(key=lambda j: -(j["gens"] * j["pop"] * (2 if j["track"] == 1 else 1)))

    t0 = time.perf_counter()
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=7) as ex:
        for res in ex.map(run_one, jobs):
            results.append(res)
            print(f"[{time.perf_counter() - t0:6.1f}s] {res['exp']} T{res['track']} s{res['seed']} "
                  f"p{res['pop']} m{res['mut']} -> prog {res['best_progress_pct']}% "
                  f"win@{res['first_win_gen']} lap {res['best_lap_sec']}", flush=True)

    (OUT / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    gen_rows = generalization(results)
    with (OUT / "generalization.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gen_rows[0].keys()))
        w.writeheader()
        w.writerows(gen_rows)
    print(f"done in {time.perf_counter() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
