# cli.py

from __future__ import annotations

import json
import logging
from pathlib import Path

import click

from .config import TrainConfig
from .utils import setup_logging, set_seed
from .data import load_cluster_df
from .embeddings import load_embeddings
from .labels import build_label_space, transform_labels
from .train import run_full_training, run_training


# ============================================================
# CLI
# ============================================================
@click.command()
@click.option("--input-tsv", required=True, type=click.Path(exists=True))
@click.option(
    "--embeddings-path",
    "--embeddings-npz",
    "embeddings_npz",
    required=True,
    type=click.Path(exists=True),
    help="Embedding file: NPZ with entries/esm2 or HDF5 with Entry/embedding.",
)
@click.option(
    "--extra-embeddings-path",
    "extra_embeddings_npz",
    default=None,
    type=click.Path(exists=True),
    help="Optional second embedding file concatenated after ID alignment.",
)
@click.option(
    "--extra-embeddings-key",
    default=None,
    type=click.Choice(["esm2", "weighted_s_s"]),
    help=(
        "For an extra NPZ file, append only this matrix. Used by "
        "ProtT5+ESMFold runs to select weighted_s_s without ESM2."
    ),
)
@click.option("--output-dir", required=True, type=click.Path())
@click.option(
    "--common-cluster-ids",
    default=None,
    type=click.Path(exists=True),
    help=(
        "Optional text file with one cluster_id per line. Metadata is filtered "
        "to this set before embedding alignment for common-intersection runs."
    ),
)

# model
@click.option(
    "--model-type",
    default="logreg",
    type=click.Choice(["logreg", "mlp", "mlp_joint", "lightgbm"]),
)

# label filtering
@click.option("--min-label-freq", default=10, type=int)
@click.option("--top-k-labels", default=100, type=int)
@click.option(
    "--label-col",
    default="go_names",
    show_default=True,
    help="Metadata column containing semicolon-separated labels.",
)
@click.option(
    "--label-allowlist-tsv",
    default=TrainConfig.label_allowlist_tsv,
    type=click.Path(exists=True),
    show_default=True,
    help="TSV with a label column defining the GO terms to keep.",
)
@click.option(
    "--tune-thresholds/--fixed-threshold",
    default=True,
    show_default=True,
    help=(
        "Tune one threshold per label by maximizing F1 on the training fold, "
        "then apply those thresholds to the test fold."
    ),
)
@click.option("--threshold-grid-size", default=101, type=int, show_default=True)

# embeddings
@click.option("--use-structure", is_flag=True, default=False)
@click.option(
    "--use-protein-properties/--no-use-protein-properties",
    default=False,
    show_default=True,
    help=(
        "Append sequence-derived protein properties such as length, pI, "
        "molecular weight, composition, aromaticity, instability, GRAVY, and charge."
    ),
)
@click.option(
    "--protein-properties-fasta",
    default=None,
    type=click.Path(exists=True),
    help=(
        "Optional FASTA mapping cluster_id to representative sequence. If omitted, "
        "the metadata must contain a Sequence/sequence/sequences column."
    ),
)
@click.option(
    "--use-taxonomy-features/--no-use-taxonomy-features",
    default=False,
    show_default=True,
    help=(
        "Append lineage features derived from host_lca_lineage_taxids and "
        "virus_lca_lineage_taxids."
    ),
)

# reproducibility
@click.option("--seed", default=42, type=int)

# model hyperparams
@click.option("--model-c", default=1.0, type=float)

@click.option("--mlp-hidden-dim", default=512, type=int)
@click.option("--mlp-layers", default=2, type=int)
@click.option("--mlp-max-iter", default=200, type=int, show_default=True)
@click.option("--early-stopping/--no-early-stopping", default=True)
@click.option("--early-stopping-patience", default=10, type=int)
@click.option("--early-stopping-validation-fraction", default=0.1, type=float)

@click.option("--lgbm-num-leaves", default=31, type=int)
@click.option("--lgbm-learning-rate", default=0.05, type=float)
@click.option("--lgbm-n-estimators", default=200, type=int)
@click.option(
    "--train-full",
    is_flag=True,
    default=False,
    help=(
        "Train a single model on the full input dataset and save it to "
        "output-dir/model.joblib for later held-out inference."
    ),
)
@click.option(
    "--save-fold-models/--no-save-fold-models",
    default=False,
    show_default=True,
    help=(
        "Save cross-validation fold model.joblib files. Aggregation does not "
        "need them, and they are large."
    ),
)
@click.option(
    "--only-fold",
    default=None,
    type=int,
    help="Run CV for only this cv_fold. Useful when embeddings are fold-specific.",
)


def main(
    input_tsv,
    embeddings_npz,
    extra_embeddings_npz,
    extra_embeddings_key,
    output_dir,
    common_cluster_ids,
    model_type,
    min_label_freq,
    top_k_labels,
    label_col,
    label_allowlist_tsv,
    tune_thresholds,
    threshold_grid_size,
    use_structure,
    use_protein_properties,
    protein_properties_fasta,
    use_taxonomy_features,
    seed,
    model_c,
    mlp_hidden_dim,
    mlp_layers,
    mlp_max_iter,
    early_stopping,
    early_stopping_patience,
    early_stopping_validation_fraction,
    lgbm_num_leaves,
    lgbm_learning_rate,
    lgbm_n_estimators,
    train_full,
    save_fold_models,
    only_fold,
):
    """
    Train multilabel keyword prediction model from ESM embeddings.

    Example:
    --------
    python -m ml_keyword_model.cli \\
        --input-tsv data.tsv.gz \\
        --embeddings-path embeddings.npz \\
        --output-dir results \\
        --model-type lightgbm
    """

    # ============================================================
    # Setup
    # ============================================================
    setup_logging()
    set_seed(seed)

    logging.info("🚀 Starting CLI pipeline")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # Config
    # ============================================================
    config = TrainConfig(
        input_tsv=input_tsv,
        embeddings_npz=embeddings_npz,
        output_dir=str(output_dir),
        extra_embeddings_npz=extra_embeddings_npz,
        extra_embeddings_key=extra_embeddings_key,
        common_cluster_ids=common_cluster_ids,

        model_type=model_type,
        use_structure=use_structure,
        use_protein_properties=use_protein_properties,
        use_taxonomy_features=use_taxonomy_features,
        protein_properties_fasta=protein_properties_fasta,

        min_label_freq=min_label_freq,
        top_k_labels=top_k_labels,
        keyword_col=label_col,
        label_allowlist_tsv=label_allowlist_tsv,
        tune_thresholds=tune_thresholds,
        threshold_grid_size=threshold_grid_size,

        model_c=model_c,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_layers=mlp_layers,
        mlp_max_iter=mlp_max_iter,
        early_stopping=early_stopping,
        early_stopping_patience=early_stopping_patience,
        early_stopping_validation_fraction=early_stopping_validation_fraction,

        lgbm_num_leaves=lgbm_num_leaves,
        lgbm_learning_rate=lgbm_learning_rate,
        lgbm_n_estimators=lgbm_n_estimators,
        save_fold_models=save_fold_models,
        train_full=train_full,
        only_fold=only_fold,

        random_seed=seed,
    )

    # Save config (important for reproducibility)
    with open(output_dir / "config.json", "w") as f:
        json.dump(config.__dict__, f, indent=2)

    logging.info("⚙️ Config:")
    logging.info(json.dumps(config.__dict__, indent=2))

    # ============================================================
    # Load data
    # ============================================================
    logging.info("📊 Loading metadata")
    df = load_cluster_df(input_tsv, config)

    if common_cluster_ids is not None:
        with open(common_cluster_ids) as f:
            common_ids = {line.strip() for line in f if line.strip()}

        before = len(df)
        df = df[df[config.cluster_id_col].astype(str).isin(common_ids)].copy()
        dropped = before - len(df)
        logging.info(
            "Common-id filter: kept %d/%d rows using %s",
            len(df),
            before,
            common_cluster_ids,
        )
        if dropped:
            logging.warning(
                "Dropped %d metadata rows outside the configured common-id set",
                dropped,
            )
        if df.empty:
            raise ValueError("No metadata rows remain after --common-cluster-ids filter")

    # ============================================================
    # Load embeddings (your logic)
    # ============================================================
    df, X = load_embeddings(
        emb_npz=embeddings_npz,
        df_meta=df,
        use_structure=use_structure,
        extra_emb_npz=extra_embeddings_npz,
        extra_embeddings_key=extra_embeddings_key,
        use_protein_properties=use_protein_properties,
        protein_properties_fasta=protein_properties_fasta,
        use_taxonomy_features=use_taxonomy_features,
    )

    taxonomy_binarizer = df.attrs.get("taxonomy_binarizer")
    if taxonomy_binarizer is not None:
        import joblib

        joblib.dump(taxonomy_binarizer, output_dir / "taxonomy_binarizer.joblib")

    # ============================================================
    # Labels
    # ============================================================
    logging.info("🏷️ Building label space")

    labels = build_label_space(df, config)
    Y, mlb = transform_labels(df, labels)

    logging.info(
        f"Labels: {len(labels)} | "
        f"Avg labels/sample: {Y.sum(axis=1).mean():.2f}"
    )

    # Save label binarizer
    import joblib
    joblib.dump(mlb, output_dir / "label_binarizer.joblib")

    # ============================================================
    # Train
    # ============================================================
    if train_full:
        results_df = run_full_training(df, X, Y, mlb, config)
    else:
        results_df = run_training(df, X, Y, mlb, config)

    # ============================================================
    # Final logging
    # ============================================================
    logging.info("📈 Final results:")
    logging.info(results_df.describe().to_string())

    logging.info(f"✅ Done. Results saved to: {output_dir}")


# ============================================================
# Entry
# ============================================================
if __name__ == "__main__":
    main()
