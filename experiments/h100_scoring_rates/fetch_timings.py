"""Fetch the original timing records and shard logs for independent verification."""

import argparse
import json
from pathlib import Path

from experiments.artifacts import cached


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("sources.json").read_text())
    for kind, run in {**manifest["runs"], "paired": manifest["paired_control"]}.items():
        for name, spec in run["timing_inputs"].items():
            cached(args.cache / kind / name, spec, fetch=True)


if __name__ == "__main__":
    main()
