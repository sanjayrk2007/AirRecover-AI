"""Shared helpers for building consistent model-artifact metadata.

Used by the ML training scripts (src/ml/train_*.py, src/ml/evaluate_*.py)
when they write a feature_schema.json / metadata file alongside a saved
model artifact.

IMPORTANT: this module only *reports* values it can actually measure
(installed package versions, the random seed and date ranges the caller
passes in). It never fabricates a value. For historical artifacts that
were trained before this module existed, missing fields should be left
out or explicitly marked "unknown" rather than guessed -- see
`mark_unknown_fields`.
"""
from __future__ import annotations

import platform
import subprocess
from pathlib import Path
from typing import Any


def collect_environment_versions() -> dict[str, str]:
    """Return installed versions of the libraries ML training depends on.

    Only reports what is actually importable in the current environment;
    a library that fails to import is reported as "not installed" rather
    than omitted silently, so metadata consumers can tell the difference
    between "not recorded" and "not present".
    """
    versions: dict[str, str] = {"python": platform.python_version()}

    for module_name, dist_name in (
        ("sklearn", "scikit-learn"),
        ("lightgbm", "lightgbm"),
        ("numpy", "numpy"),
        ("pandas", "pandas"),
    ):
        try:
            module = __import__(module_name)
            versions[dist_name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[dist_name] = "not installed"

    return versions


def current_git_commit(root: Path) -> str | None:
    """Best-effort short git commit hash for traceability. Returns None if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def build_metadata(
    *,
    root: Path,
    model_name: str,
    target: str,
    training_script: str,
    training_period: str,
    validation_period: str | None,
    evaluation_period: str | None,
    selected_configuration: dict[str, Any] | None,
    validation_metrics: dict[str, Any] | None,
    random_seed: int | None,
    calibration_method: str | None = None,
    selected_threshold: float | None = None,
    threshold_selection_basis: str | None = None,
    extra_notes: str | None = None,
) -> dict[str, Any]:
    """Assemble a metadata dict with only measured/caller-supplied values.

    Any argument left as None is written as None (JSON null) rather than
    omitted, so downstream readers can see explicitly that it was not
    available/applicable rather than mistaking its absence for an
    oversight.
    """
    return {
        "model_name": model_name,
        "target": target,
        "training_script": training_script,
        "training_period": training_period,
        "validation_period": validation_period,
        "evaluation_period": evaluation_period,
        "evaluation_period_caveat": (
            "Q3 2025 has previously been used for model/configuration "
            "comparisons in this project and is NOT a pristine unseen "
            "holdout. Treat Q3 metrics as retrospective reporting only, "
            "never as the basis for model or threshold selection."
            if evaluation_period and "q3" in evaluation_period.lower()
            else None
        ),
        "selected_configuration": selected_configuration,
        "validation_metrics": validation_metrics,
        "random_seed": random_seed,
        "calibration_method": calibration_method,
        "selected_threshold": selected_threshold,
        "threshold_selection_basis": threshold_selection_basis,
        "environment_versions": collect_environment_versions(),
        "git_commit": current_git_commit(root),
        "notes": extra_notes,
    }
