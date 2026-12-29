"""Compatibility exports for v0.1.0 notebooks."""

from ipm.statistics.aggregates import ROOT, MODELS, TASKS, load, slope, contrasts, bh, checks

__all__ = ["ROOT", "MODELS", "TASKS", "load", "slope", "contrasts", "bh", "checks"]
if __name__ == "__main__":
    checks()
