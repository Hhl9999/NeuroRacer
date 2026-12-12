"""main.py — CLI entry point for NeuroRacer (Pygame UI, headless training, & multi-seed benchmark)."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from .evolution import CSV_COLUMNS, Evolution
from .game import RacerGame
from .track import build_track


def _run_headless(args: argparse.Namespace) -> None:
    track = build_track(args.track - 1, seed=args.seed)
    evo = Evolution(
        lambda: RacerGame(track, target_laps=args.laps),
        size=args.pop,
        mutation=args.mutation,
        seed=args.seed,
    )
    print(f"NeuroRacer Headless Training — {track.name} [{track.difficulty}]")
    print(
        f"Half-Width: {track.half_width:.0f}px | Obstacles: {len(track.obstacles)} | "
        f"Laps: {args.laps} | Pop: {args.pop} | Base Mut: {args.mutation:.2%} | Seed: {args.seed}"
    )
    print("-" * 92)
    print(
        f"{'Gen':>4s} | {'Best Fit':>9s} | {'Avg Fit':>8s} | {'Std':>7s} | "
        f"{'Prog':>6s} | {'Wins':>4s} | {'Lap':>7s} | {'Syn':>5s} | {'Mut':>6s}"
    )
    print("-" * 92)

    t0 = time.perf_counter()
    for _ in range(args.gens):
        entry = evo.run_current_generation()
        lap_str = f"{entry.best_lap_sec:6.2f}s" if entry.best_lap_sec is not None else "     --"
        print(
            f"{entry.gen:4d} | {entry.best:9.1f} | {entry.avg:8.1f} | {entry.std:7.1f} | "
            f"{entry.best_progress * 100:5.1f}% | {entry.wins:4d} | {lap_str} | "
            f"{entry.best_synapses:5d} | {entry.mutation_rate * 100:5.1f}%"
        )
        evo.next_generation()

    elapsed = time.perf_counter() - t0
    print("-" * 92)
    print(
        f"Done in {elapsed:.2f}s | Best Ever: {evo.best_ever:.1f} (Gen {evo.champion_gen}) | "
        f"First Win: {evo.first_win_gen or 'None'} | Best Lap: "
        f"{f'{evo.best_lap_ever:.2f}s' if evo.best_lap_ever else '--'}"
    )

    if args.export:
        csv_path = Path(args.export)
        evo.export_csv(csv_path)
        json_path = csv_path.with_name(f"{csv_path.stem}_summary.json")
        evo.export_summary_json(
            json_path,
            extra_meta={
                "track_id": args.track,
                "track_name": track.name,
                "difficulty": track.difficulty,
                "half_width": track.half_width,
                "obstacles": len(track.obstacles),
                "target_laps": args.laps,
            },
        )
        print(f"Exported telemetry CSV -> {csv_path}")
        print(f"Exported summary JSON  -> {json_path}")

    if args.save and evo.champion is not None:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        evo.champion.save(
            out,
            metadata={
                "track_id": args.track - 1,
                "track_name": track.name,
                "difficulty": track.difficulty,
                "generation": evo.champion_gen,
                "best_fitness": round(evo.best_ever, 2),
                "best_lap_sec": evo.best_lap_ever,
            },
        )
        print(f"Saved champion genome -> {out}")


def _run_benchmark(args: argparse.Namespace) -> None:
    track_ids = [int(x.strip()) for x in args.tracks.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    master_csv = out_dir / "all_runs.csv"
    master_fields = ["track_id", "track_name", "difficulty", "half_width", "obstacles", "seed", *CSV_COLUMNS]
    summaries: list[dict] = []

    print(
        f"NeuroRacer Multi-Track Benchmark | Tracks={track_ids} | Seeds={seeds} | "
        f"Gens={args.gens} | Pop={args.pop} | Laps={args.laps}"
    )
    print("=" * 98)

    t_all = time.perf_counter()
    with master_csv.open("w", newline="", encoding="utf-8") as mf:
        master_writer = csv.DictWriter(mf, fieldnames=master_fields)
        master_writer.writeheader()

        for tid in track_ids:
            for seed in seeds:
                t0 = time.perf_counter()
                track = build_track(tid - 1, seed=seed)
                evo = Evolution(
                    lambda tr=track: RacerGame(tr, target_laps=args.laps),
                    size=args.pop,
                    mutation=args.mutation,
                    seed=seed,
                )
                for _ in range(args.gens):
                    evo.run_current_generation()
                    evo.next_generation()
                dt = time.perf_counter() - t0

                run_csv = out_dir / f"track{tid}_seed{seed}.csv"
                evo.export_csv(run_csv)

                for entry in evo.history:
                    row = entry.to_csv_row()
                    master_writer.writerow(
                        {
                            "track_id": tid,
                            "track_name": track.name,
                            "difficulty": track.difficulty,
                            "half_width": track.half_width,
                            "obstacles": len(track.obstacles),
                            "seed": seed,
                            **row,
                        }
                    )

                best_prog = max((h.best_progress for h in evo.history), default=0.0)
                final_win_rate = evo.history[-1].win_rate * 100.0 if evo.history else 0.0
                lap_str = f"{evo.best_lap_ever:5.2f}s" if evo.best_lap_ever is not None else "   --"
                print(
                    f"{track.name:30s} | seed={seed:3d} | {dt:5.1f}s | "
                    f"1stWin={str(evo.first_win_gen or '--'):>4s} | "
                    f"BestProg={best_prog * 100:5.1f}% | BestFit={evo.best_ever:7.1f} | "
                    f"BestLap={lap_str} | FinalWin%={final_win_rate:5.1f}%"
                )

                summaries.append(
                    {
                        "track_id": tid,
                        "track_name": track.name,
                        "difficulty": track.difficulty,
                        "half_width": track.half_width,
                        "obstacles": len(track.obstacles),
                        "seed": seed,
                        "generations": args.gens,
                        "population": args.pop,
                        "elapsed_sec": round(dt, 3),
                        "first_win_gen": evo.first_win_gen or None,
                        "best_progress_pct": round(best_prog * 100.0, 2),
                        "best_fitness": round(evo.best_ever, 3),
                        "champion_gen": evo.champion_gen,
                        "best_lap_sec": round(evo.best_lap_ever, 4) if evo.best_lap_ever is not None else None,
                        "final_win_rate_pct": round(final_win_rate, 2),
                        "csv_file": run_csv.name,
                    }
                )

    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "config": {
                    "tracks": track_ids,
                    "seeds": seeds,
                    "generations": args.gens,
                    "population": args.pop,
                    "base_mutation": args.mutation,
                    "target_laps": args.laps,
                },
                "total_elapsed_sec": round(time.perf_counter() - t_all, 3),
                "runs": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("=" * 98)
    print(f"Combined dataset -> {master_csv}")
    print(f"Summary JSON     -> {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="neuroracer",
        description="NeuroRacer — 2D Self-Driving AI using NeuroMario's neuroevolution architecture",
    )
    parser.add_argument("--track", type=int, default=1, choices=(1, 2, 3, 4), help="Track number (1-4)")
    parser.add_argument(
        "--mode",
        type=str,
        default="home",
        choices=("home", "solo", "evolve", "race"),
        help="Initial UI page (default: home lobby)",
    )
    parser.add_argument("--laps", type=int, default=1, help="Laps required to finish (default: 1)")
    parser.add_argument("--pop", type=int, default=60, help="Population size (default: 60)")
    parser.add_argument("--mutation", type=float, default=0.08, help="Base mutation rate (default: 0.08)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--warmup", type=int, default=0, help="Pre-evolve N generations before opening UI")
    parser.add_argument("--load", type=str, default=None, help="Load a saved champion JSON on startup")
    parser.add_argument("--headless", action="store_true", help="Run fast headless training in terminal")
    parser.add_argument("--gens", type=int, default=50, help="Generations for --headless or --benchmark")
    parser.add_argument("--export", type=str, default=None, help="Export per-generation CSV (+ summary JSON) in --headless mode")
    parser.add_argument("--save", type=str, default=None, help="Path to save champion JSON after --headless")
    parser.add_argument("--benchmark", action="store_true", help="Run multi-track, multi-seed batch benchmark")
    parser.add_argument("--tracks", type=str, default="1,2,3", help="Comma-separated track IDs for --benchmark (default: 1,2,3)")
    parser.add_argument("--seeds", type=str, default="1,2,3", help="Comma-separated seeds for --benchmark (default: 1,2,3)")
    parser.add_argument("--out", type=str, default="data/benchmark", help="Output directory for --benchmark data")
    args = parser.parse_args()

    if args.benchmark:
        _run_benchmark(args)
        return

    if args.headless:
        _run_headless(args)
        return

    from .ui import NeuroRacerApp

    app = NeuroRacerApp(
        track_id=args.track - 1,
        pop_size=args.pop,
        mutation=args.mutation,
        seed=args.seed,
        warmup=args.warmup,
        target_laps=args.laps,
        start_page=args.mode,
        load_path=args.load,
    )
    app.run()


if __name__ == "__main__":
    main()
