"""Synthetic example from Methods 3.9. Run from the repository root."""

from ipm.statistics.aggregates import contrasts

d, c = contrasts([-0.1], [-0.4])
print(f"Signed difference {d:+.1f}, strength difference {c:+.1f}")
