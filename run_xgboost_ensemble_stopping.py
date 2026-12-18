# Copyright 2026 Maksym Eingorn
# SPDX-License-Identifier: Apache-2.0

# run_xgboost_ensemble_stopping.py

from environment import configure_environment

configure_environment()

from typing import cast

import config
from storage import get_dataset_output_dir, load_prepared_data
from stopping.xgboost_ensemble_stopping import (
    get_xgboost_stopping_output_dir, run_xgboost_ensemble_aware_stopping
)
from tuning.feature_sets import (
    get_development_data, validate_xgboost_feature_set
)


def main() -> None:
    """Run repeated cross-fitted XGBoost ensemble-aware Optuna stopping."""
    validate_xgboost_feature_set(config.XGBOOST_FEATURE_SET)

    prepared_data_dir = get_dataset_output_dir(
        config.PREPARED_DATA_DIR, config.DATASET_NAME, config.DATA_SPLIT_SEED
    )

    arrays, _ = load_prepared_data(prepared_data_dir)

    X_dev, y_dev = get_development_data(arrays, config.XGBOOST_FEATURE_SET)

    output_dir = get_xgboost_stopping_output_dir(
        config.STOPPING_RESULTS_DIR,
        config.DATASET_NAME,
        config.DATA_SPLIT_SEED,
        config.XGBOOST_FEATURE_SET
    )

    summary = run_xgboost_ensemble_aware_stopping(
        X_dev,
        y_dev,
        output_dir=output_dir,
        feature_set=config.XGBOOST_FEATURE_SET,
        meta_n_splits=config.XGBOOST_STOPPING_META_N_SPLITS,
        meta_n_repeats=config.XGBOOST_STOPPING_META_N_REPEATS,
        checkpoint_trials=config.XGBOOST_STOPPING_CHECKPOINT_TRIALS,
        patience=config.XGBOOST_STOPPING_PATIENCE,
        max_trials=config.XGBOOST_STOPPING_MAX_TRIALS,
        max_workers=config.XGBOOST_STOPPING_MAX_WORKERS,
        inner_n_splits=config.XGBOOST_N_SPLITS,
        n_estimators_min=config.XGBOOST_N_ESTIMATORS_MIN,
        n_estimators_max=config.XGBOOST_N_ESTIMATORS_MAX,
        n_estimators_step=config.XGBOOST_N_ESTIMATORS_STEP,
        greedy_pool_size=config.GREEDY_POOL_SIZE,
        greedy_ensemble_size=config.GREEDY_ENSEMBLE_SIZE,
        greedy_allow_repeats=config.GREEDY_ALLOW_REPEATS,
        seed=config.RANDOM_SEED,
        verbose=False
    )

    selected_budget = cast(int, summary["selected_budget"])

    selected_brier_score = cast(
        float, summary["selected_cross_fitted_brier_score"]
    )

    stopping_checkpoint = cast(int, summary["stopping_checkpoint"])

    stop_reason = cast(str, summary["stop_reason"])

    print("XGBoost ensemble-aware HPO stopping completed.")
    print(f"Selected Optuna budget: {selected_budget} trials")
    print(
        f"Selected mean repeated cross-fitted ensemble Brier score: "
        f"{selected_brier_score:.5f}"
    )
    print(f"Stopping checkpoint: {stopping_checkpoint} trials")
    print(f"Stop reason: {stop_reason}")
    print(f"Stopping results saved to: {output_dir}")


if __name__ == "__main__":
    main()
