from sklearn.preprocessing import MultiLabelBinarizer
import pandas as pd

from .data import load_allowed_labels


def build_label_space(df, config):
    all_labels = [l for row in df["keyword_list"] for l in row]
    counts = pd.Series(all_labels).value_counts()

    allowed_labels = load_allowed_labels(config.label_allowlist_tsv)
    if allowed_labels is not None:
        return [label for label in allowed_labels if counts.get(label, 0) > 0]

    labels = counts[counts >= config.min_label_freq].index.tolist()

    if config.top_k_labels:
        labels = labels[: config.top_k_labels]

    return labels


def transform_labels(df, labels):
    mlb = MultiLabelBinarizer(classes=labels)
    Y = mlb.fit_transform(df["keyword_list"])
    return Y, mlb
