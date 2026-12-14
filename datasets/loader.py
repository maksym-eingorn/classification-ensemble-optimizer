# Copyright 2026 Maksym Eingorn
# SPDX-License-Identifier: Apache-2.0

# datasets/loader.py

import numpy as np

from datasets.breast_cancer import load_breast_cancer_dataset
from datasets.digits_binary import load_binary_digits_dataset
from datasets.spambase import load_spambase_dataset


def load_dataset(dataset_name: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a supported binary classification dataset through a common
    dataset-independent interface.

    This function acts as a centralized dispatcher between the project's dataset
    configuration and the individual dataset-specific loading implementations.

    Each dataset-specific loader is responsible for acquiring the original data,
    establishing the numerical array representation, and ensuring the
    appropriate binary class-label convention. Dataset-specific details are
    therefore encapsulated within the corresponding loader rather than
    propagated throughout the downstream machine learning pipeline.

    The common representation consists of a two-dimensional feature matrix X and
    a one-dimensional binary target vector y:

        X.shape = (n_samples, n_features)
        y.shape = (n_samples,)

    Each feature row X[i] corresponds to the target label y[i]. The number of
    samples and features may differ between datasets, but the structural and
    numerical conventions remain consistent.

    All currently supported datasets use the binary target set {0, 1}, where
    class 1 is treated as the positive class. Its semantic interpretation
    depends on the selected dataset:

        breast_cancer:
            0 = benign
            1 = malignant

        digits_binary:
            0 = digit zero
            1 = digit one

        spambase:
            0 = non-spam
            1 = spam

    This common representation allows downstream preprocessing, hyperparameter
    optimization, out-of-fold probability generation, ensemble selection, and
    evaluation to operate independently of the chosen dataset.

    Parameters
    ----------
    dataset_name : str
        Exact identifier of the dataset to load.

        Currently supported identifiers:

        "breast_cancer"
            Breast Cancer Wisconsin (Diagnostic) dataset.
            Contains 569 samples and 30 numerical features.

        "digits_binary"
            Binary subset of the handwritten Digits dataset, restricted to
            digits 0 and 1.
            Contains 360 samples and 64 numerical features.

        "spambase"
            UCI Spambase dataset for binary email classification.
            Contains 4601 samples and 57 numerical features derived from word
            frequencies, character frequencies, and capital-letter run-length
            statistics.

        Dataset identifiers are case-sensitive.

    Returns
    -------
    X : np.ndarray
        Original feature matrix with dtype np.float64.
        Shape: (n_samples, n_features).

    y : np.ndarray
        Binary target vector with dtype np.int64.
        Shape: (n_samples,).

        Contains the class labels 0 and 1, with the dataset-specific
        interpretation of the positive class described above.

    Raises
    ------
    ValueError
        If dataset_name does not match a supported dataset identifier.

    Notes
    -----
    Dataset loading is deliberately separated from development/test
    partitioning, statistical preprocessing, model training, and evaluation. In
    particular, no feature transformation parameters are estimated from the
    complete dataset by this function.

    This separation allows the downstream pipeline to determine which
    observations may be used to estimate preprocessing parameters at each stage
    of the experimental procedure.

    The Breast Cancer Wisconsin and Digits datasets are obtained through
    scikit-learn's built-in dataset-loading functions. Spambase is loaded from a
    fixed local copy of the original UCI data file, whose structural and
    numerical properties are validated by its dataset-specific loader.

    These differences in data acquisition are encapsulated within the
    individual loading implementations. The downstream pipeline receives the
    same numerical feature-target representation regardless of the selected
    dataset's original source or storage format.

    To extend the project with another binary classification dataset, a
    corresponding dataset-specific loader can be implemented and registered in
    this dispatcher. The new loader should preserve the common feature-target
    representation, sample alignment, numerical data types, and binary target
    convention.

    The remaining configuration, validation, and experimental requirements
    should also be considered when integrating a new dataset into the project.
    """
    if dataset_name == "breast_cancer":
        return load_breast_cancer_dataset()

    if dataset_name == "digits_binary":
        return load_binary_digits_dataset()

    if dataset_name == "spambase":
        return load_spambase_dataset()

    # Reject unsupported dataset identifiers explicitly rather than silently
    # falling back to a default dataset. A silent fallback could cause an
    # experiment to operate on unintended data while its configuration and
    # output paths refer to a different dataset, compromising the interpretation
    # and reproducibility of results.
    raise ValueError(
        f"Unsupported dataset: {dataset_name}. "
        "Currently supported: breast_cancer, digits_binary, spambase."
    )
