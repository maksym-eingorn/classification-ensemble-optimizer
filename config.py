# Copyright 2026 Maksym Eingorn
# SPDX-License-Identifier: Apache-2.0

# config.py

import os

# --- General settings ---

RANDOM_SEED = 42

# Controls only the development/test split.
DATA_SPLIT_SEED = 100

# --- Dataset settings ---

# Currently supported: "breast_cancer", "digits_binary", "spambase"
DATASET_NAME = "spambase"

TEST_SIZE = 0.2

# --- XGBoost Optuna tuning ---

# Supported feature set: "original"
XGBOOST_FEATURE_SET = "original"

XGBOOST_N_TRIALS = 1000
XGBOOST_N_JOBS = 1
XGBOOST_N_SPLITS = 5
XGBOOST_N_ESTIMATORS_MIN = 100
XGBOOST_N_ESTIMATORS_MAX = 1000
XGBOOST_N_ESTIMATORS_STEP = 50
XGBOOST_VERBOSE = True

# --- XGBoost ensemble-aware HPO stopping ---

# Number of folds in each stratified development-set meta-partition.
XGBOOST_STOPPING_META_N_SPLITS = 5

# Number of independently reshuffled stratified meta-partitions whose
# repeat-level cross-fitted Brier scores are averaged at each checkpoint.
XGBOOST_STOPPING_META_N_REPEATS = 5

# Number of additional Optuna trials run per meta-fold between stopping checks.
XGBOOST_STOPPING_CHECKPOINT_TRIALS = 100

# Stop after this many consecutive checkpoints fail to improve the best
# mean repeated cross-fitted downstream-ensemble Brier score.
XGBOOST_STOPPING_PATIENCE = 10

# Hard upper limit for each meta-fold Optuna trajectory.
XGBOOST_STOPPING_MAX_TRIALS = 1000

# Maximum number of repeated meta-fold Optuna trajectories run in parallel.
# Each individual Optuna study and each XGBoost model remain single-threaded.
XGBOOST_STOPPING_MAX_WORKERS = 5

# --- LightGBM Optuna tuning ---

# Supported feature set: "original"
LIGHTGBM_FEATURE_SET = "original"

LIGHTGBM_N_TRIALS = 1000
LIGHTGBM_N_JOBS = 1
LIGHTGBM_N_SPLITS = 5
LIGHTGBM_N_ESTIMATORS_MIN = 100
LIGHTGBM_N_ESTIMATORS_MAX = 1000
LIGHTGBM_N_ESTIMATORS_STEP = 50
LIGHTGBM_VERBOSE = True

# --- LightGBM ensemble-aware HPO stopping ---

# Number of folds in each stratified development-set meta-partition.
LIGHTGBM_STOPPING_META_N_SPLITS = 5

# Number of independently reshuffled stratified meta-partitions whose
# repeat-level cross-fitted Brier scores are averaged at each checkpoint.
LIGHTGBM_STOPPING_META_N_REPEATS = 5

# Number of additional Optuna trials run per meta-fold between stopping checks.
LIGHTGBM_STOPPING_CHECKPOINT_TRIALS = 100

# Stop after this many consecutive checkpoints fail to improve the best
# mean repeated cross-fitted downstream-ensemble Brier score.
LIGHTGBM_STOPPING_PATIENCE = 10

# Hard upper limit for each meta-fold Optuna trajectory.
LIGHTGBM_STOPPING_MAX_TRIALS = 1000

# Maximum number of repeated meta-fold Optuna trajectories run in parallel.
# Each individual Optuna study and each LightGBM model remain single-threaded.
LIGHTGBM_STOPPING_MAX_WORKERS = 5

# --- Multi-seed stopping analysis ---

# Development/test split seeds included in the aggregate stopping analysis.
ANALYSIS_DATA_SPLIT_SEEDS = tuple(range(1, 101))

# Absolute tolerance used only to classify effectively equal analysis results.
ANALYSIS_TIE_TOLERANCE = 1e-12

# --- Logistic Regression Optuna tuning ---

# Supported feature set: "original"
# Standardization is fitted separately within each CV training fold.
LOGISTIC_REGRESSION_FEATURE_SET = "original"

LOGISTIC_REGRESSION_N_TRIALS = 100
LOGISTIC_REGRESSION_N_JOBS = 1
LOGISTIC_REGRESSION_N_SPLITS = 5
LOGISTIC_REGRESSION_MAX_ITER = 20000
LOGISTIC_REGRESSION_TOL = 1e-4
LOGISTIC_REGRESSION_VERBOSE = True

# --- Convex triplet ensemble search ---

TRIPLET_TOP_N = 1000

# Use all available logical CPU cores except one for the native C++/OpenMP
# triplet search. The C++ RAII guard applies this only during the search call
# and then restores the previous OpenMP thread setting.
TRIPLET_N_THREADS = max(1, (os.cpu_count() or 2) - 1)

# --- Greedy ensemble selection ---

# Number of the best individual models considered by greedy selection.
# Set to None to use the full model zoo.
GREEDY_POOL_SIZE = None

# Number of greedy selection steps. With repeats enabled, this is the total
# number of model selections, not necessarily the number of unique models.
GREEDY_ENSEMBLE_SIZE = 3

# Caruana-style greedy ensemble selection allows the same model to be selected
# multiple times; final convex weights are selection counts divided by the
# total number of selections.
GREEDY_ALLOW_REPEATS = True

# --- Output paths ---

PREPARED_DATA_DIR = "prepared_data"
OPTUNA_RESULTS_DIR = "optuna_results"
ENSEMBLE_RESULTS_DIR = "ensemble_results"
STOPPING_RESULTS_DIR = "stopping_results"
ANALYSIS_RESULTS_DIR = "analysis_results"
