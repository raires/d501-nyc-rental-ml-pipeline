#!/usr/bin/env python
"""Load a local pipeline artifact, perform basic cleaning, and save the result."""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "components"))
from pipeline_utils.tracking import Artifact, init_run


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):
    run = init_run(job_type="basic_cleaning")
    run.config.update(args)

    # Download input artifact. This will also log that this script is using this
    # particular version of the artifact in the selected tracking backend.
    logger.info("Downloading input data artifact %s", args.input_artifact)
    artifact_local_path = run.use_artifact(args.input_artifact).file()
    df = pd.read_csv(artifact_local_path)

    logger.info(
        "Filtering prices to the inclusive range %s through %s",
        args.min_price,
        args.max_price,
    )
    df = df[df["price"].between(args.min_price, args.max_price)].copy()

    logger.info("Converting last_review to datetime")
    df["last_review"] = pd.to_datetime(df["last_review"])

    logger.info("Removing listings outside the NYC geographic bounds")
    in_nyc_bounds = df["longitude"].between(-74.25, -73.50) & df[
        "latitude"
    ].between(40.5, 41.2)
    removed_rows = int((~in_nyc_bounds).sum())
    df = df[in_nyc_bounds].copy()
    logger.info("Removed %s listings outside the NYC bounds", removed_rows)

    output_path = "clean_sample.csv"
    logger.info("Saving cleaned data to %s", output_path)
    df.to_csv(output_path, index=False)

    artifact = Artifact(
        args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )
    artifact.add_file(output_path)
    run.log_artifact(artifact)
    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Name and version of the input artifact",
        required=True,
    )
    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name for the cleaned output artifact",
        required=True,
    )
    parser.add_argument(
        "--output_type",
        type=str,
        help="Artifact type used to categorize the cleaned output",
        required=True,
    )
    parser.add_argument(
        "--output_description",
        type=str,
        help="Description for the cleaned output artifact",
        required=True,
    )
    parser.add_argument(
        "--min_price",
        type=float,
        help="Minimum accepted nightly price in dollars",
        required=True,
    )
    parser.add_argument(
        "--max_price",
        type=float,
        help="Maximum accepted nightly price in dollars",
        required=True,
    )

    args = parser.parse_args()
    go(args)
