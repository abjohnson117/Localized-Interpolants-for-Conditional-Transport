"""Local interpolation schedules for conditional transport with triangular flows.

Shared building blocks (schedules, Gaussian formulas, networks, training, sampling,
statistics, plotting) used by both benchmarks in ``triangular_paths.problems``.
"""

import jax

jax.config.update("jax_enable_x64", True)   # schedules and targets in float64; networks are float32

SCHEDULES = ("linear", "global", "local")
