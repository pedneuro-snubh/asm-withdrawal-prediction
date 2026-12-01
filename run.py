"""
Development and temporal validation of the ASM withdrawal models, end to end.

    python run.py                      # synthetic demo data
    python run.py --data real          # data/real/development.csv + temporal.csv
    python run.py --stage temporal     # rerun one stage (development | temporal | report)

Stages run in order: development (nested CV, selection, final fit), temporal
(locked models scored on the temporal sample, Platt sensitivity analysis),
report (tables, figures, results.md). Outputs go to results/<data>/.
"""
import argparse
import logging
import os

import yaml

from src import development, figures, report, tables, temporal
from src.data import load_development, load_temporal
from src.paths import Paths

STAGES = ("development", "temporal", "report")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="synthetic", choices=["synthetic", "real"])
    ap.add_argument("--stage", default="all", choices=("all",) + STAGES)
    ap.add_argument("--out", default=None, help="results directory (default results/<data>)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    files = config["data"][args.data]
    paths = Paths(args.out or os.path.join("results", args.data))

    dev = load_development(files["development"])
    tmp = load_temporal(files["temporal"], dev)
    run = STAGES if args.stage == "all" else (args.stage,)

    if "development" in run:
        development.run(dev, paths, config)
    if "temporal" in run:
        temporal.run(dev, tmp, paths, config)
    if "report" in run:
        tables.build(dev, tmp, paths, config)
        figures.build(dev, paths, config["random_state"])
        report.build(paths, args.data)
        logging.info(f"Done: {paths.report}")


if __name__ == "__main__":
    main()
