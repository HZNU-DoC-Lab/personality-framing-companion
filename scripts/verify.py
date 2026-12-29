"""Compatibility command for the full release check."""

from ipm.verify import verify

if __name__ == "__main__":
    verify()
    from ipm.statistics.aggregates import checks

    checks()
