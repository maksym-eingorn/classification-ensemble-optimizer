# Copyright 2026 Maksym Eingorn
# SPDX-License-Identifier: Apache-2.0

# datasets/breast_cancer.py

import numpy as np
from sklearn.datasets import load_breast_cancer


def load_breast_cancer_dataset() -> tuple[np.ndarray, np.ndarray]:
    """
    Load the Breast Cancer Wisconsin (Diagnostic) dataset for binary
    probabilistic classification.

    The dataset contains 569 samples, each described by 30 real-valued features
    computed from digitized images of fine needle aspirates of breast masses.
    The features characterize properties of cell nuclei, including radius,
    texture, perimeter, area, smoothness, compactness, concavity, concave
    points, symmetry, and fractal dimension.

    For each of these ten properties, the dataset provides three summary
    measurements: the mean, the standard error, and the worst value, resulting
    in 30 features per sample.

    The original dataset contains 357 benign and 212 malignant samples.
    Scikit-learn encodes malignant samples as 0 and benign samples as 1. This
    project reverses that encoding so that malignancy represents the positive
    class:

        0 = benign
        1 = malignant

    The transformation is defined as

        y = 1 - y_original.

    This is a bijective transformation on the binary label set {0, 1}: it
    changes the semantic interpretation of the labels without changing the
    underlying classification problem or the class distribution.

    Under this convention, a predicted positive-class probability p(x)
    represents the estimated probability that a sample is malignant:

        p(x) = P(y = 1 | x).

    Maintaining a consistent positive-class convention is important throughout
    model training, out-of-fold prediction, ensemble construction, and
    evaluation. In particular, the binary Brier score compares predicted
    positive-class probabilities with the corresponding binary target values.

    Returns
    -------
    X : np.ndarray
        Original feature matrix with dtype np.float64.
        Shape: (569, 30).

        Each row represents one sample, and each column represents one numerical
        feature. The original feature values are preserved without
        standardization or other statistical transformations.

    y : np.ndarray
        Binary target vector with dtype np.int64.
        Shape: (569,).

        Contains 357 zeros (benign samples) and 212 ones (malignant samples).
        The ordering of the labels corresponds exactly to the ordering of the
        rows in X.

    Notes
    -----
    This function is responsible only for dataset acquisition, numerical
    representation, and target-label normalization. Development/test
    partitioning and feature standardization are handled separately.

    Keeping dataset loading independent of statistical preprocessing allows
    preprocessing parameters to be estimated from the appropriate training
    partition rather than from the complete dataset.

    The dataset is used as a benchmark for classification and ensemble
    optimization methodology, not as a clinically validated diagnostic system.
    """
    data = load_breast_cancer()

    # Normalize the numerical representation at the dataset boundary. Use
    # double-precision floating-point values for the feature matrix and 64-bit
    # integers for the discrete class labels. This establishes a consistent
    # array representation across the supported datasets without changing the
    # original feature values or sample ordering.
    X = np.asarray(data.data, dtype=np.float64)
    y_original = np.asarray(data.target, dtype=np.int64)

    # Reverse the original binary encoding: malignant (0) becomes 1, and benign
    # (1) becomes 0. Consequently, downstream positive-class probabilities refer
    # to malignancy rather than benignity.
    #
    # The transformation is applied elementwise, preserving the correspondence
    # between feature rows and target labels.
    y = 1 - y_original

    return X, y
