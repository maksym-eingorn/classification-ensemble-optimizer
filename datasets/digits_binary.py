# Copyright 2026 Maksym Eingorn
# SPDX-License-Identifier: Apache-2.0

# datasets/digits_binary.py

import numpy as np
from sklearn.datasets import load_digits


def load_binary_digits_dataset() -> tuple[np.ndarray, np.ndarray]:
    """
    Load a binary subset of the Digits dataset for probabilistic classification
    of handwritten zeros and ones.

    The original scikit-learn Digits dataset contains 1797 grayscale images
    representing the ten handwritten digits from 0 to 9. Each image has a
    spatial resolution of 8 x 8 pixels, with pixel intensity values ranging from
    0 to 16.

    In the tabular representation provided by scikit-learn, each
    two-dimensional image is flattened into a one-dimensional vector containing
    64 numerical features. Consequently, conventional tabular classification
    algorithms can operate directly on these image representations without
    requiring an image-specific model architecture.

    This function restricts the original multiclass classification problem to
    the following two classes:

        0 = digit zero
        1 = digit one

    All samples belonging to digits 2 through 9 are excluded. The resulting
    dataset contains 360 samples: 178 handwritten zeros and 182 handwritten
    ones.

    Unlike a one-versus-rest transformation, in which one class is distinguished
    from all remaining classes, this construction retains only two of the
    original classes. The resulting learning problem is therefore the
    discrimination between handwritten zeros and ones within the selected
    population.

    The original labels of these two classes already correspond to the project's
    binary target convention, so no label remapping is necessary.

    Under this convention, a predicted positive-class probability p(x)
    represents the estimated probability that an image belongs to digit one,
    conditional on the binary classification task:

        p(x) = P(y = 1 | x).

    Returns
    -------
    X : np.ndarray
        Original pixel-intensity feature matrix with dtype np.float64.
        Shape: (360, 64).

        Each row represents one handwritten digit image, and each column
        corresponds to a fixed pixel position in the flattened 8 x 8 image. The
        original pixel intensities are preserved without normalization or
        standardization.

    y : np.ndarray
        Binary target vector with dtype np.int64.
        Shape: (360,).

        Contains 178 zeros and 182 ones. The ordering of the labels corresponds
        exactly to the ordering of the rows in X.

    Notes
    -----
    The selected subset has an approximately balanced class distribution. This
    provides a complementary benchmark to the Breast Cancer Wisconsin dataset,
    which has a different feature representation and a more pronounced class
    imbalance.

    Both datasets conform to the same binary classification interface, allowing
    the downstream hyperparameter optimization, probability prediction, ensemble
    selection, and evaluation infrastructure to operate without dataset-specific
    implementations.

    The function performs deterministic class-based sample filtering. It does
    not shuffle the samples, randomly subsample either class, apply statistical
    feature transformations, or create development and test partitions.

    The resulting task is a restricted binary benchmark rather than a general
    ten-class handwritten-digit recognition problem.
    """
    data = load_digits()

    # Obtain the complete multiclass dataset before restricting it to the binary
    # classification task. X_all contains one flattened 64-dimensional image per
    # row, while y_all contains the original integer digit labels from 0 to 9.
    #
    # Use the same feature and target data types as the other dataset loaders to
    # maintain a consistent downstream interface.
    X_all = np.asarray(data.data, dtype=np.float64)
    y_all = np.asarray(data.target, dtype=np.int64)

    # Construct a Boolean inclusion mask over the original samples. The
    # elementwise logical OR retains a sample if its original class label is
    # either 0 or 1 and excludes every other digit.
    #
    # The mask has shape (n_samples_all,), with one Boolean value corresponding
    # to each row of the original feature matrix.
    mask = (y_all == 0) | (y_all == 1)

    # Apply the identical mask to the feature matrix and target vector. Boolean
    # indexing along the sample dimension preserves the relative ordering of the
    # retained samples and their labels.
    #
    # This shared indexing operation is essential for maintaining feature-target
    # alignment: every retained feature row must correspond to the target label
    # at the same array index.
    X = X_all[mask]
    y = y_all[mask]

    return X, y
