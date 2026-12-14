# Spambase Dataset

## Source and Attribution

This directory contains the original Spambase dataset obtained from the UCI Machine Learning Repository.

**Dataset creators:** Mark Hopkins, Erik Reeber, George Forman, and Jaap Suermondt.

**Year:** 1999

**Dataset page:** https://archive.ics.uci.edu/dataset/94/spambase

**Original download archive:** https://archive.ics.uci.edu/static/public/94/spambase.zip

**DOI:** https://doi.org/10.24432/C53G6X

### Citation

Hopkins, M., Reeber, E., Forman, G., & Suermondt, J. (1999). Spambase [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C53G6X.

## License

The Spambase dataset is distributed under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.

License details: https://creativecommons.org/licenses/by/4.0/

The dataset is subject to its original license, independently of the Apache License 2.0 applicable to the project's source code.

## Dataset Characteristics

| Property                        | Value                                      |
|---------------------------------|--------------------------------------------|
| Number of observations          | 4,601                                      |
| Number of numerical features    | 57                                         |
| Number of classes               | 2                                          |
| Non-spam observations (class 0) | 2,788                                      |
| Spam observations (class 1)     | 1,813                                      |
| File format                     | Headerless, comma-separated numerical data |
| Target column                   | Last column                                |

The input features comprise 48 word-frequency measurements, six character-frequency measurements, and three statistics describing sequences of capital letters.

The original feature definitions and accompanying documentation are available from the UCI Machine Learning Repository.

## Data Integrity and Reproducibility

The file `spambase.data` is an unchanged copy of the original dataset file distributed by UCI.

No observations, features, or class labels have been removed, reordered, relabeled, or otherwise modified in the bundled file.

The accompanying `SHA256SUMS` file records its SHA-256 checksum. To verify the integrity of the dataset, execute the following command from this directory:

```bash
shasum -a 256 -c SHA256SUMS
```

Bundling a fixed copy of the original data allows experiments to be performed without network access and avoids dependence on future changes to external dataset acquisition services.

Dataset loading, validation, development/test partitioning, and statistical preprocessing are handled separately by the project's Python implementation.

## Methodological Considerations

Spambase reflects the characteristics of a particular historical email collection. Some features are associated with the individuals, organizations, and geographical context represented in that collection.

The dataset is used as a fixed academic benchmark for probabilistic classification, hyperparameter optimization, and ensemble optimization rather than as a representative sample of contemporary email traffic.

Identical numerical feature vectors do not necessarily imply identical original emails, because the feature extraction process is not uniquely invertible.

Any alternative treatment of repeated feature vectors, including deduplication or group-aware partitioning, should be explicitly documented as a separate experimental protocol.