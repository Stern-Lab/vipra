from dataclasses import dataclass

from pathlib import Path as _Path

# The paper's label allowlist: terms present in at least 0.5% of clusters at both
# identity thresholds. The 1% file this previously defaulted to is a wider,
# superseded cut and is not what the published models were trained on.
RELEASE_ROOT = _Path(__file__).resolve().parents[3]
DEFAULT_LABEL_ALLOWLIST = str(
    RELEASE_ROOT / "data_release/benchmark_cohorts/go_terms_above_0.5_percent_in_both_FINAL.tsv"
)


@dataclass(frozen=True)
class TrainConfig:
    input_tsv: str
    embeddings_npz: str
    output_dir: str
    extra_embeddings_npz: str | None = None
    extra_embeddings_key: str | None = None
    common_cluster_ids: str | None = None

    cluster_id_col: str = "cluster_id"
    keyword_col: str = "go_names"
    fold_col: str = "cv_fold"
    keyword_sep: str = ";"
    label_allowlist_tsv: str | None = DEFAULT_LABEL_ALLOWLIST

    min_label_freq: int = 10
    top_k_labels: int | None = 100
    tune_thresholds: bool = True
    threshold_grid_size: int = 101

    model_type: str = "logreg"
    use_structure: bool = False
    use_protein_properties: bool = False
    use_taxonomy_features: bool = False
    protein_properties_fasta: str | None = None

    # logreg
    model_c: float = 1.0

    # mlp / mlp_joint
    mlp_hidden_dim: int = 512
    mlp_layers: int = 2
    mlp_max_iter: int = 200
    early_stopping: bool = True
    early_stopping_patience: int = 10
    early_stopping_validation_fraction: float = 0.1

    # lightgbm
    lgbm_num_leaves: int = 31
    lgbm_learning_rate: float = 0.05
    lgbm_n_estimators: int = 200

    save_fold_models: bool = False
    train_full: bool = False
    only_fold: int | None = None
    random_seed: int = 42
