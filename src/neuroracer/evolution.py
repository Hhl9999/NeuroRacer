"""evolution.py — Population of agents + neuroevolution loop + rich telemetry export.

Pipeline per generation:
  evaluate (all agents drive simultaneously)
  -> rank by fitness & record comprehensive statistics
  -> keep top 8% elites unchanged
  -> tournament selection (k=3) from top 40%
  -> 60% neuron-wise crossover / 40% clone
  -> Gaussian weight/bias mutation + connection mask toggle
  -> 4% fresh random immigrants
  -> adaptive mutation boost when progress stagnates
"""

from __future__ import annotations

import csv
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .core import DEFAULT_OUTPUT_BIAS_NUDGE, NN_LAYERS, RNG, Genome


class AgentGame(Protocol):
    """Minimal environment interface expected by Evolution."""

    alive: bool
    won: bool
    frame: int

    def reset(self) -> None: ...
    def observe(self, out: np.ndarray) -> None: ...
    def step(self, left: bool, right: bool, gas: bool, brake: bool) -> None: ...
    def fitness(self) -> float: ...
    def progress(self) -> float: ...
    def avg_speed(self) -> float: ...
    def lap_time_sec(self) -> float | None: ...


CSV_COLUMNS: tuple[str, ...] = (
    "gen",
    "best_fitness",
    "median_fitness",
    "avg_fitness",
    "std_fitness",
    "min_fitness",
    "best_progress_pct",
    "avg_progress_pct",
    "wins",
    "win_rate_pct",
    "best_lap_sec",
    "avg_lap_sec",
    "best_avg_speed",
    "pop_avg_speed",
    "avg_survival_frames",
    "max_survival_frames",
    "mutation_rate",
    "stagnation",
    "best_active_synapses",
    "avg_active_synapses",
    "synapse_density_pct",
    "best_origin",
    "elapsed_sec",
)


@dataclass
class GenEntry:
    gen: int
    best: float
    median: float
    avg: float
    std: float
    min_fit: float
    wins: int
    win_rate: float
    best_progress: float
    avg_progress: float
    best_lap_sec: float | None = None
    avg_lap_sec: float | None = None
    best_avg_speed: float = 0.0
    pop_avg_speed: float = 0.0
    avg_frames: float = 0.0
    max_frames: int = 0
    mutation_rate: float = 0.08
    stagnation: int = 0
    best_synapses: int = 0
    avg_synapses: float = 0.0
    total_synapses: int = 1
    best_origin: str = "new"
    elapsed_sec: float = 0.0

    def to_csv_row(self) -> dict[str, object]:
        density = (self.avg_synapses / max(1, self.total_synapses)) * 100.0
        return {
            "gen": self.gen,
            "best_fitness": round(self.best, 3),
            "median_fitness": round(self.median, 3),
            "avg_fitness": round(self.avg, 3),
            "std_fitness": round(self.std, 3),
            "min_fitness": round(self.min_fit, 3),
            "best_progress_pct": round(self.best_progress * 100.0, 2),
            "avg_progress_pct": round(self.avg_progress * 100.0, 2),
            "wins": self.wins,
            "win_rate_pct": round(self.win_rate * 100.0, 2),
            "best_lap_sec": round(self.best_lap_sec, 4) if self.best_lap_sec is not None else "",
            "avg_lap_sec": round(self.avg_lap_sec, 4) if self.avg_lap_sec is not None else "",
            "best_avg_speed": round(self.best_avg_speed, 3),
            "pop_avg_speed": round(self.pop_avg_speed, 3),
            "avg_survival_frames": round(self.avg_frames, 2),
            "max_survival_frames": self.max_frames,
            "mutation_rate": round(self.mutation_rate, 5),
            "stagnation": self.stagnation,
            "best_active_synapses": self.best_synapses,
            "avg_active_synapses": round(self.avg_synapses, 2),
            "synapse_density_pct": round(density, 2),
            "best_origin": self.best_origin,
            "elapsed_sec": round(self.elapsed_sec, 3),
        }


@dataclass
class GenSummary:
    entry: GenEntry
    order: list[int]
    fits: list[float]


class Evolution:
    """Neuroevolution population manager (elitism, tournament selection, crossover, mutation, immigrants)."""

    def __init__(
        self,
        game_factory: Callable[[], AgentGame],
        *,
        size: int = 60,
        mutation: float = 0.08,
        sigma: float = 0.35,
        seed: int | None = None,
        layers: tuple[int, ...] = NN_LAYERS,
    ) -> None:
        self.game_factory = game_factory
        self.size = size
        self.base_mutation = mutation
        self.sigma = sigma
        self.layers = layers
        self.seed = seed if seed is not None else (int(time.time() * 1000) & 0xFFFFFF)
        self.rng = RNG(self.seed)
        self.start_time = time.perf_counter()

        self.generation: int = 1
        self.history: list[GenEntry] = []
        self.best_ever: float = 0.0
        self.best_lap_ever: float | None = None
        self.champion: Genome | None = None
        self.champion_gen: int = 0
        self.stagnation: int = 0
        self.total_evals: int = 0
        self.last_summary: GenSummary | None = None
        self.first_win_gen: int = 0

        self.pop: list[Genome] = [
            Genome.random(self.layers, self.rng, output_bias_nudge=DEFAULT_OUTPUT_BIAS_NUDGE)
            for _ in range(self.size)
        ]
        self.origin: list[str] = ["new"] * self.size
        self.hues: list[float] = [(i * 137.5) % 360.0 for i in range(self.size)]
        self.games: list[AgentGame] = [self.game_factory() for _ in range(self.size)]
        self.acts: list[list[np.ndarray]] = [g.make_acts() for g in self.pop]
        self.obs: np.ndarray = np.zeros((self.layers[0],), dtype=np.float32)
        self.outs: list[tuple[bool, bool, bool, bool]] = [
            (False, False, False, False) for _ in range(self.size)
        ]
        self.frame: int = 0
        self.finished: bool = False

    @property
    def mutation_rate(self) -> float:
        return self.base_mutation * (1.0 + min(2.0, self.stagnation * 0.2))

    def alive_count(self) -> int:
        return sum(1 for g in self.games if g.alive and not g.won)

    def win_count(self) -> int:
        return sum(1 for g in self.games if g.won)

    def leader_index(self) -> int:
        """Index of the best-performing car (preferring alive/won cars)."""
        best_idx = 0
        best_score = -1e18
        for i, g in enumerate(self.games):
            score = g.fitness() + (50.0 if (g.alive or g.won) else 0.0)
            if score > best_score:
                best_score = score
                best_idx = i
        return best_idx

    def tick(self) -> None:
        """Advance every active agent by exactly one simulation frame."""
        if self.finished:
            return
        self.frame += 1
        active = 0
        for i in range(self.size):
            game = self.games[i]
            if not game.alive or game.won:
                continue
            game.observe(self.obs)
            out = self.pop[i].forward(self.obs, self.acts[i])
            left = bool(out[0] > 0.0)
            right = bool(out[1] > 0.0)
            gas = bool(out[2] > 0.0)
            brake = bool(out[3] > 0.0)
            self.outs[i] = (left, right, gas, brake)
            game.step(left, right, gas, brake)
            if game.alive and not game.won:
                active += 1
        if active == 0:
            self.finish()

    def finish(self) -> None:
        """Score the generation and record rich statistics, champion, and history."""
        if self.finished:
            return
        self.finished = True
        fits = [g.fitness() for g in self.games]
        order = sorted(range(self.size), key=lambda idx: fits[idx], reverse=True)
        best_idx = order[0]
        best = fits[best_idx]
        avg = sum(fits) / len(fits)
        median = statistics.median(fits)
        std = statistics.pstdev(fits) if len(fits) > 1 else 0.0
        min_fit = fits[order[-1]]

        progs = [g.progress() for g in self.games]
        avg_prog = sum(progs) / len(progs)
        wins = self.win_count()
        win_rate = wins / self.size

        lap_times = [
            t for g in self.games if g.won and (t := g.lap_time_sec()) is not None
        ]
        best_lap = min(lap_times) if lap_times else None
        avg_lap = (sum(lap_times) / len(lap_times)) if lap_times else None
        if best_lap is not None and (
            self.best_lap_ever is None or best_lap < self.best_lap_ever
        ):
            self.best_lap_ever = best_lap

        speeds = [g.avg_speed() for g in self.games]
        frames = [g.frame for g in self.games]
        syn_counts = [genome.active_count() for genome in self.pop]
        total_syn = self.pop[0].total_count()
        cur_mut = self.mutation_rate

        self.total_evals += self.size
        if wins > 0 and self.first_win_gen == 0:
            self.first_win_gen = self.generation
        if best > self.best_ever:
            self.best_ever = best
            self.champion = self.pop[best_idx].clone()
            self.champion_gen = self.generation
            self.stagnation = 0
        else:
            self.stagnation += 1

        entry = GenEntry(
            gen=self.generation,
            best=best,
            median=median,
            avg=avg,
            std=std,
            min_fit=min_fit,
            wins=wins,
            win_rate=win_rate,
            best_progress=progs[best_idx],
            avg_progress=avg_prog,
            best_lap_sec=best_lap,
            avg_lap_sec=avg_lap,
            best_avg_speed=speeds[best_idx],
            pop_avg_speed=sum(speeds) / len(speeds),
            avg_frames=sum(frames) / len(frames),
            max_frames=max(frames),
            mutation_rate=cur_mut,
            stagnation=self.stagnation,
            best_synapses=syn_counts[best_idx],
            avg_synapses=sum(syn_counts) / len(syn_counts),
            total_synapses=total_syn,
            best_origin=self.origin[best_idx],
            elapsed_sec=time.perf_counter() - self.start_time,
        )
        self.history.append(entry)
        self.last_summary = GenSummary(entry=entry, order=order, fits=fits)

    def next_generation(self) -> None:
        """Breed the next generation using elites, tournament crossover, mutation, immigrants."""
        if not self.finished:
            self.finish()
        assert self.last_summary is not None
        order = self.last_summary.order
        fits = self.last_summary.fits
        n = self.size
        rng = self.rng

        next_pop: list[Genome] = []
        next_origin: list[str] = []

        # 1. Elites: top 8% survive unchanged
        elites = max(2, round(n * 0.08))
        for e in range(elites):
            next_pop.append(self.pop[order[e]].clone())
            next_origin.append("elite")

        # 2. Parent pool: top 40% with k=3 tournament selection
        pool_size = max(4, round(n * 0.40))
        pool = order[:pool_size]

        def tournament() -> Genome:
            best_c = pool[rng.int(0, len(pool) - 1)]
            for _ in range(2):
                cand = pool[rng.int(0, len(pool) - 1)]
                if fits[cand] > fits[best_c]:
                    best_c = cand
            return self.pop[best_c]

        # 3. Children: 60% neuron-wise crossover, 40% clone + weight & topology mutation
        immigrants = max(1, round(n * 0.04))
        rate = self.mutation_rate
        struct_rate = rate * 0.12
        while len(next_pop) < n - immigrants:
            parent_a = tournament()
            if rng.next() < 0.6:
                child = Genome.crossover(parent_a, tournament(), rng)
            else:
                child = parent_a.clone()
            child.mutate(rng, rate, self.sigma, struct_rate)
            next_pop.append(child)
            next_origin.append("child")

        # 4. Fresh random immigrants (4%) to preserve genetic diversity
        while len(next_pop) < n:
            next_pop.append(
                Genome.random(
                    self.layers, rng, output_bias_nudge=DEFAULT_OUTPUT_BIAS_NUDGE
                )
            )
            next_origin.append("new")

        self.pop = next_pop
        self.origin = next_origin
        self.generation += 1
        for game in self.games:
            game.reset()
        self.acts = [g.make_acts() for g in self.pop]
        self.outs = [(False, False, False, False) for _ in range(self.size)]
        self.frame = 0
        self.finished = False

    def run_current_generation(self) -> GenEntry:
        """Fast-forward the current generation to completion."""
        while not self.finished:
            self.tick()
        assert self.last_summary is not None
        return self.last_summary.entry

    def export_csv(self, path: str | Path) -> Path:
        """Export per-generation telemetry table to CSV for external plotting/analysis."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
            writer.writeheader()
            for entry in self.history:
                writer.writerow(entry.to_csv_row())
        return out_path

    def export_summary_json(self, path: str | Path, extra_meta: dict | None = None) -> Path:
        """Export experiment metadata + high-level results + full history as JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "population_size": self.size,
                "base_mutation": self.base_mutation,
                "sigma": self.sigma,
                "seed": self.seed,
                "layers": list(self.layers),
                **(extra_meta or {}),
            },
            "results": {
                "generations_completed": len(self.history),
                "total_evaluations": self.total_evals,
                "best_fitness_ever": round(self.best_ever, 3),
                "champion_gen": self.champion_gen,
                "first_win_gen": self.first_win_gen or None,
                "best_lap_sec": round(self.best_lap_ever, 4) if self.best_lap_ever is not None else None,
                "final_best_progress_pct": round(self.history[-1].best_progress * 100.0, 2) if self.history else 0.0,
                "final_win_rate_pct": round(self.history[-1].win_rate * 100.0, 2) if self.history else 0.0,
                "champion_active_synapses": self.champion.active_count() if self.champion else None,
            },
            "history": [entry.to_csv_row() for entry in self.history],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path
