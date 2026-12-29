import pandas as pd


def load_allowed_labels(path):
    if path is None:
        return None

    terms = pd.read_csv(path, sep="\t")
    candidate_columns = ["label", "go_term", "term"]
    column = next((col for col in candidate_columns if col in terms.columns), None)
    if column is None:
        if len(terms.columns) == 1:
            column = terms.columns[0]
        else:
            raise ValueError(
                f"{path} must contain one of the columns: "
                f"{candidate_columns!r} or a single unlabeled value column"
            )
    labels = terms[column].dropna().astype(str).str.strip()
    return [label for label in labels if label]


def parse_keywords(x, sep=";"):
    if pd.isna(x):
        return []
    return [k.strip() for k in str(x).split(sep) if k.strip()]


def load_cluster_df(path, config):
    df = pd.read_csv(path, sep="\t", compression="infer")
    if config.keyword_col not in df.columns:
        raise ValueError(f"{path} missing configured label column: {config.keyword_col}")

    df[config.cluster_id_col] = df[config.cluster_id_col].astype(str)
    df["keyword_list"] = df[config.keyword_col].apply(
        lambda x: parse_keywords(x, config.keyword_sep)
    )
    allowed_labels = load_allowed_labels(config.label_allowlist_tsv)
    if allowed_labels is not None:
        allowed = set(allowed_labels)
        df["keyword_list"] = df["keyword_list"].apply(
            lambda labels: [label for label in labels if label in allowed]
        )

    df = df[df["keyword_list"].map(len) > 0].copy()

    return df
