"""Callables and dataclasses shared by tests, importable from fresh processes."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Population:
    positions: np.ndarray
    labels: list[str]
    scale: float = 1.0


def mean_spectrum(
    signal: np.ndarray, *, window: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    frames = signal.reshape(-1, window)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.fft.rfftfreq(window), power.mean(axis=0)


def spectra(
    seeds: np.ndarray,
    /,
    population: Population,
    *,
    bins: int = 128,
    workers: int = 4,
) -> np.ndarray:
    return seeds * bins + population.positions.sum() + workers
