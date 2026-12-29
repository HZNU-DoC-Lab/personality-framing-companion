"""One entry point for public verification, figure generation and authorised reanalysis."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "verify",
            "statistics",
            "index",
            "check-inputs",
            "figures",
            "plan",
            "run",
            "refit",
            "panels",
            "similarity",
        ),
    )
    options = parser.parse_args(sys.argv[1:2])
    sys.argv = [sys.argv[0] + " " + options.action, *sys.argv[2:]]
    if options.action == "verify":
        if len(sys.argv) != 1:
            parser.error("verify takes no arguments")
        from ipm.verify import verify

        verify()
        from ipm.statistics.aggregates import checks

        checks()
    elif options.action == "index":
        from ipm.records import main as index

        index()
    elif options.action == "statistics":
        from ipm.statistics.public import main as statistics

        statistics()
    elif options.action == "figures":
        from ipm.visualization.figures import main as draw

        draw()
    elif options.action == "similarity":
        from ipm.statistics.similarity import main as compare

        compare()
    elif options.action == "panels":
        from ipm.visualization.panels import main as tables

        tables()
    else:
        from ipm.workflow import cli

        cli(options.action)


if __name__ == "__main__":
    main()
