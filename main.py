import json
import os
import sys
import tempfile

import hydra
import mlflow
from omegaconf import DictConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "components"))
from pipeline_utils.tracking import (
    has_artifact_alias,
    set_artifact_alias,
    sync_trackio_static,
)

_steps = [
    "download",
    "basic_cleaning",
    "data_check",
    "data_split",
    "train_random_forest",
    # NOTE: We do not include this in the steps so it is not run by mistake.
    # You first need to promote a model export to "prod" before you can run this,
    # then you need to run this step explicitly
#    "test_regression_model"
]


# This automatically reads in the configuration
@hydra.main(version_base=None, config_name='config', config_path='.')  # Adding version_base for Python 3.13 compatibility
def go(config: DictConfig):

    # Steps to execute
    steps_par = config["main"]["steps"]
    active_steps = (
        [step.strip() for step in steps_par.split(",")]
        if steps_par != "all"
        else _steps
    )

    project_root = hydra.utils.get_original_cwd()
    components_repository = os.path.join(
        project_root,
        config["main"]["components_repository"],
    )
    os.environ["D501_ARTIFACTS_DIR"] = os.path.join(
        project_root, ".d501_artifacts"
    )
    if (
        os.environ.get("D501_TRACKING_BACKEND", "local").strip().lower()
        == "trackio"
        and os.environ.get("TRACKIO_SPACE_SDK", "gradio").strip().lower()
        == "static"
    ):
        sync_space_id = os.environ.pop("TRACKIO_SPACE_ID", None)
        if sync_space_id:
            os.environ.setdefault("TRACKIO_SYNC_SPACE_ID", sync_space_id)
        os.environ["TRACKIO_DIR"] = os.path.join(project_root, ".trackio_data")
    original_working_directory = os.getcwd()

    # Move to a temporary directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        os.chdir(tmp_dir)
        try:

            if "download" in active_steps:
                _ = mlflow.run(
                    os.path.join(components_repository, "get_data"),
                    "main",
                    env_manager="conda",
                    parameters={
                        "sample": config["etl"]["sample"],
                        "artifact_name": "sample.csv",
                        "artifact_type": "raw_data",
                        "artifact_description": "Raw file as downloaded",
                    },
                )

            if "basic_cleaning" in active_steps:
                _ = mlflow.run(
                    os.path.join(project_root, "src", "basic_cleaning"),
                    "main",
                    env_manager="conda",
                    parameters={
                        "input_artifact": "sample.csv:latest",
                        "output_artifact": "clean_sample.csv",
                        "output_type": "clean_sample",
                        "output_description": (
                            "Price and NYC geography filtered; last_review converted; "
                            "missing values retained"
                        ),
                        "min_price": config["etl"]["min_price"],
                        "max_price": config["etl"]["max_price"],
                    },
                )

                # Keep the first cleaned dataset as the reference for later samples.
                if not has_artifact_alias("clean_sample.csv", "reference"):
                    set_artifact_alias("clean_sample.csv:latest", "reference")

            if "data_check" in active_steps:
                _ = mlflow.run(
                    os.path.join(project_root, "src", "data_check"),
                    "main",
                    env_manager="conda",
                    parameters={
                        "csv": "clean_sample.csv:latest",
                        "ref": "clean_sample.csv:reference",
                        "kl_threshold": config["data_check"]["kl_threshold"],
                        "min_price": config["etl"]["min_price"],
                        "max_price": config["etl"]["max_price"],
                    },
                )

            if "data_split" in active_steps:
                _ = mlflow.run(
                    os.path.join(components_repository, "train_val_test_split"),
                    "main",
                    env_manager="conda",
                    parameters={
                        "input": "clean_sample.csv:latest",
                        "test_size": config["modeling"]["test_size"],
                        "random_seed": config["modeling"]["random_seed"],
                        "stratify_by": config["modeling"]["stratify_by"],
                    },
                )

            if "train_random_forest" in active_steps:

                # Serialize the configured Random Forest parameters for the component.
                rf_config = os.path.join(tmp_dir, "rf_config.json")
                with open(rf_config, "w", encoding="utf-8") as fp:
                    json.dump(
                        dict(config["modeling"]["random_forest"].items()),
                        fp,
                    )

                _ = mlflow.run(
                    os.path.join(project_root, "src", "train_random_forest"),
                    "main",
                    env_manager="conda",
                    parameters={
                        "trainval_artifact": "trainval_data.csv:latest",
                        "val_size": config["modeling"]["val_size"],
                        "random_seed": config["modeling"]["random_seed"],
                        "stratify_by": config["modeling"]["stratify_by"],
                        "rf_config": rf_config,
                        "max_tfidf_features": config["modeling"][
                            "max_tfidf_features"
                        ],
                        "output_artifact": "random_forest_export",
                    },
                )

                # The default run is the production candidate until more runs are
                # compared and the alias is changed explicitly.
                if not has_artifact_alias("random_forest_export", "prod"):
                    set_artifact_alias(
                        "random_forest_export:latest", "prod"
                    )

            if "test_regression_model" in active_steps:
                _ = mlflow.run(
                    os.path.join(components_repository, "test_regression_model"),
                    "main",
                    env_manager="conda",
                    parameters={
                        "mlflow_model": "random_forest_export:prod",
                        "test_dataset": "test_data.csv:latest",
                    },
                )

        finally:
            os.chdir(original_working_directory)

        sync_trackio_static()


if __name__ == "__main__":
    go()
