"""Check baseline settings, validation, patience and neutral behaviour with synthetic trials."""

import csv
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from .. import LBH
from ..config import LBHConfig, BenchmarkConfig
from .benchmark import experiment
from .excel_export import FIELDS
from .settings import load_config, validate
from .patience import entry_patiences


def main():
    """Validate the current experiment and compare it with the packaged preset.

    The mocked relaxation returns a constant energy. This isolates both
    neutral policies and forces restarts at known boundaries. Temporary
    directories are removed afterwards. Run without Python's -O flag so
    assertions are active.

    :raises AssertionError: If a policy check or a baseline invariant fails.
        A deliberate change to experiment() only changes the final comparison
        message when the new settings are valid.
    """
    problem, config, benchmark = experiment()
    current = validate(benchmark.preset(problem, config))
    assert len(FIELDS) == 149
    c = LBHConfig()
    b = BenchmarkConfig()
    expected = load_config("v38_cn9_baseline")
    from dataclasses import asdict

    assert dict(**c.search_parameters(), **asdict(b), n_atoms=75, optimizer="repo") == expected
    assert b.seed_start == 7530001 and b.workers == b.runs == 6
    assert entry_patiences(
        {"surface": range(45), "intermediate": range(22), "core": range(8)},
        expected["layer_multipliers"],
    ) == {"surface": 45, "intermediate": 44, "core": 8}
    for mutate in (
        lambda: replace(c, global_patience=0),
        lambda: replace(c.surface, beta=-1),
        lambda: replace(b, target=None, stop_at_target=True),
    ):
        try:
            mutate()
        except (ValueError, TypeError):
            continue
        raise AssertionError("Invalid config accepted")
    # Identical energies on every step force deterministic patience resets.
    with TemporaryDirectory() as tmp:
        coords = np.arange(21, dtype=float).reshape(7, 3)
        for policy in (True, False):
            preset = dict(
                expected, n_atoms=7, global_patience=3, coordinates=False, accept_neutral=policy
            )
            path = Path(tmp) / str(policy)
            with (
                patch.object(LBH, "generate_restart", return_value=(coords.copy(), 9)),
                patch.object(
                    LBH, "relax_and_evaluate", return_value=(coords.copy(), -1.0, 0.0, 0.0)
                ),
            ):
                result = LBH.run_sequential(
                    7,
                    3,
                    7,
                    path,
                    {"mode": "mock"},
                    config=preset,
                    problem_factory=lambda n, o: type("MockProblem", (), {"n_atoms": n})(),
                )
            assert result["random_restarts"] == 2
            assert result["accepted"] == (7 if policy else 0)
            with (path / "episodes.csv").open(newline="") as stream:
                assert [int(r["attempts"]) for r in csv.DictReader(stream)] == [3, 3, 1]
    print("Configuration and synthetic checks passed. No physical search was run.")
    print("Current experiment matches baseline:", current == expected)


if __name__ == "__main__":
    main()
