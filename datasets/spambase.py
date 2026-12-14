# Copyright 2026 Maksym Eingorn
# SPDX-License-Identifier: Apache-2.0

# datasets/spambase.py

from pathlib import Path

import numpy as np


def load_spambase_dataset() -> tuple[np.ndarray, np.ndarray]:
    """
    Load the Spambase dataset for binary probabilistic classification of email
    messages as spam or non-spam.

    The dataset was introduced in 1999 and is distributed by the UCI Machine
    Learning Repository. It contains 4601 observations, each represented by 57
    numerical features derived from an email message.

    Unlike datasets containing the original text of documents, Spambase provides
    a fixed-dimensional numerical representation of each email. The features are
    divided into three groups:

    1. Word-frequency features (48 features).

       Each feature represents the percentage of words in an email corresponding
       to a particular predefined word:

           100 * (number of occurrences of the selected word)
               / (total number of words).

    2. Character-frequency features (6 features).

       Each feature represents the percentage of characters in an email
       corresponding to a particular predefined character:

           100 * (number of occurrences of the selected character)
               / (total number of characters).

    3. Capital-letter run-length statistics (3 features).

       These describe the average length, maximum length, and combined length of
       contiguous sequences of capital letters in an email.

    The first two groups consist of percentages with values in [0, 100]. The
    capital-letter statistics are not percentages and may have substantially
    larger numerical values.

    This heterogeneous feature representation provides a complementary
    benchmark to the biomedical measurements of the Breast Cancer Wisconsin
    dataset and the pixel intensities of the binary Digits dataset.

    The original target labels follow the project's binary classification
    convention:

        0 = non-spam
        1 = spam

    Consequently, no target-label remapping is necessary.

    The dataset contains 2788 non-spam and 1813 spam observations, corresponding
    to approximately 60.6% and 39.4% of the dataset, respectively.

    Under this convention, a predicted positive-class probability p(x)
    represents the estimated probability that an email with numerical feature
    representation x belongs to the spam class:

        p(x) = P(y = 1 | x).

    Returns
    -------
    X : np.ndarray
        Original feature matrix with dtype np.float64.
        Shape: (4601, 57).

        Each row represents one email observation, and each column corresponds
        to one numerical feature in the original dataset.

        Feature values, feature ordering, and sample ordering are preserved
        without normalization or standardization.

    y : np.ndarray
        Binary target vector with dtype np.int64.
        Shape: (4601,).

        Contains 2788 zeros and 1813 ones. Each target label corresponds exactly
        to the feature row at the same array index.

    Raises
    ------
    FileNotFoundError
        If the bundled Spambase data file is unavailable.

    ValueError
        If the data cannot be parsed as a numerical matrix or violates the
        expected dataset dimensions, numerical validity, feature ranges, target
        encoding, or class distribution.

    Notes
    -----
    The dataset is loaded from a fixed local copy of the original UCI data file
    rather than downloaded dynamically at runtime. This removes network
    availability from the experimental workflow and provides a stable data
    source for reproducible experiments.

    The path is resolved relative to the location of this Python module, rather
    than relative to the process's current working directory.

    Because the dataset originates from an external numerical file, its
    structural and numerical properties are validated explicitly before the data
    are passed to the downstream ML pipeline.

    The function does not impute missing values, remove observations, eliminate
    duplicate feature vectors, shuffle samples, estimate statistical
    preprocessing parameters, or create development and test partitions.

    Preserving the original observations maintains the canonical benchmark.
    Alternative treatments of duplicate feature vectors should be defined and
    evaluated as separate experimental protocols.

    Some features reflect the historical email collection from which the dataset
    was constructed. The dataset is therefore used as an academic benchmark
    rather than as a representative sample of contemporary email traffic.

    References
    ----------
    Hopkins, M., Reeber, E., Forman, G., & Suermondt, J. (1999).
    Spambase [Dataset]. UCI Machine Learning Repository.
    https://doi.org/10.24432/C53G6X

    The dataset is distributed under the CC BY 4.0 license.
    See resources/spambase/README.md for attribution and provenance.
    """
    # Resolve the data path relative to this module. Unlike a path relative to
    # the current working directory, this remains valid when the loader is
    # imported from another working directory.
    data_path = (
        Path(__file__).resolve().parent
        / "resources" / "spambase" / "spambase.data"
    )

    if not data_path.is_file():
        raise FileNotFoundError(
            f"Spambase dataset file was not found: {data_path}. "
            "See datasets/resources/spambase/README.md."
        )

    # The original UCI file is a headerless, comma-separated numerical matrix.
    # Each row contains 57 input features followed by one binary target label,
    # giving 58 values per observation.
    #
    # Read the complete matrix as double-precision floating-point values.
    # Validate the target values before converting them to the project's integer
    # target representation.
    #
    # Disabling comment processing prevents unexpected comment text from being
    # silently interpreted as valid dataset formatting.
    data = np.loadtxt(
        data_path,
        delimiter=",",
        dtype=np.float64,
        comments=None,
        encoding="utf-8",
        ndmin=2
    )

    # Verify the dimensions of the canonical dataset before interpreting
    # individual columns. An unexpected shape may indicate a truncated,
    # modified, or incorrectly formatted data file.
    if data.shape != (4601, 58):
        raise ValueError(
            f"Spambase data must have shape (4601, 58), got {data.shape}."
        )

    # Reject non-finite numerical values rather than silently imputing them or
    # removing the affected observations. Such transformations would change the
    # experimental dataset and require an explicitly defined preprocessing
    # policy.
    if not np.all(np.isfinite(data)):
        raise ValueError(
            "Spambase data must contain only finite numerical values."
        )

    # Separate the feature matrix from the final target column. The same row
    # ordering is retained in both representations, preserving the
    # correspondence between observations and labels.
    #
    # Copy the feature matrix so that the returned array contains only the
    # features in an independent contiguous representation.
    X = data[:, :-1].copy()
    y_original = data[:, -1]

    # The first 54 features consist of 48 word-frequency percentages and six
    # character-frequency percentages. All are defined on the closed interval
    # [0, 100].
    #
    # The remaining three features are capital-letter statistics and must not be
    # subjected to the same percentage-range constraint.
    frequency_features = X[:, :54]

    if np.any(frequency_features < 0.0) or np.any(frequency_features > 100.0):
        raise ValueError("Spambase frequency features must lie in [0, 100].")

    # The original dataset defines the final three features as capital-letter
    # run-length statistics with values of at least 1.
    capital_run_features = X[:, 54:]

    if np.any(capital_run_features < 1.0):
        raise ValueError(
            "Spambase capital-run-length features must be at least 1."
        )

    # The average capital-run length may be fractional. In contrast, the longest
    # run length and total capital-letter count are integer-valued quantities,
    # even though they are stored in the floating-point feature matrix.
    integer_capital_run_features = X[:, 55:]

    if not np.all(
        integer_capital_run_features == np.floor(integer_capital_run_features)
    ):
        raise ValueError(
            "Spambase longest and total capital-run-length features must be "
            "integer-valued."
        )

    # Validate the original target values before integer conversion. Converting
    # first could silently truncate an invalid fractional label, such as 0.5, to
    # an apparently valid integer class label.
    if not np.all((y_original == 0.0) | (y_original == 1.0)):
        raise ValueError("Spambase target labels must be either 0 or 1.")

    # The original label encoding already matches the project's convention:
    # class 0 denotes non-spam and class 1 denotes spam. Only the numerical data
    # type needs to be changed.
    y = y_original.astype(np.int64)

    # Verify the original class distribution. Together with the shape and
    # numerical checks, this provides an additional safeguard against incomplete
    # or inadvertently modified benchmark data.
    #
    # These structural checks complement, but do not replace, the SHA-256
    # integrity reference stored alongside the original file.
    n_non_spam = int(np.count_nonzero(y == 0))
    n_spam = int(np.count_nonzero(y == 1))

    if n_non_spam != 2788 or n_spam != 1813:
        raise ValueError(
            "Unexpected Spambase class distribution: "
            f"got {n_non_spam} non-spam and {n_spam} spam observations; "
            "expected 2788 and 1813, respectively."
        )

    return X, y
