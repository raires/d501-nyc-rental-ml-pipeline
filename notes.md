# Local project checklist

- Run `mlflow run .` from the repository root.
- Confirm generated artifacts and run metrics appear in `.d501_artifacts/`.
- Inspect the executed `EDA.ipynb` and retain the observations about missing values, price bounds, and date conversion.
- Confirm the first cleaned dataset has the `reference` alias and the trained model has the `prod` alias in `.d501_artifacts/index.json`.
- Run `mlflow run . -P steps=test_regression_model` after the model is trained.
- Before release `1.0.1`, add the geographic-boundary filter and rerun the pipeline with `sample2.csv`.

This local workflow does not create a public W&B project. See the tracking note in `README.md`.
