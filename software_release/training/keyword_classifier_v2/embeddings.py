# embeddings.py

import ast
import logging
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer

from .protein_properties import build_protein_property_matrix


def _decode_h5_string(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _validate_embedding_matrix(entries: np.ndarray, mat: np.ndarray, source: str):
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"{source} has invalid embedding shape: {mat.shape}")
    if len(entries) != mat.shape[0]:
        raise ValueError(
            f"{source} Entry/embedding row mismatch: {len(entries)} vs {mat.shape[0]}"
        )

    finite = np.isfinite(mat).all(axis=1)
    nonzero = np.any(mat != 0, axis=1)
    bad = np.where(~(finite & nonzero))[0]
    if len(bad):
        examples = [(int(i), str(entries[i])) for i in bad[:10]]
        raise ValueError(
            f"{source} has {len(bad):,} invalid embedding rows; examples: {examples}"
        )


def _valid_embedding_mask(mat: np.ndarray) -> np.ndarray:
    return np.isfinite(mat).all(axis=1) & np.any(mat != 0, axis=1)


def _impute_invalid_structure_rows(
    entries: np.ndarray,
    mat: np.ndarray,
    source: str,
) -> tuple[np.ndarray, int]:
    if mat.ndim != 2 or mat.shape[0] == 0 or mat.shape[1] == 0:
        raise ValueError(f"{source} has invalid embedding shape: {mat.shape}")
    if len(entries) != mat.shape[0]:
        raise ValueError(
            f"{source} Entry/embedding row mismatch: {len(entries)} vs {mat.shape[0]}"
        )

    valid = _valid_embedding_mask(mat)
    if np.all(valid):
        return mat, 0

    bad = np.where(~valid)[0]
    examples = [(int(i), str(entries[i])) for i in bad[:10]]
    if np.any(valid):
        fill = mat[valid].mean(axis=0).astype(np.float32)
    else:
        logging.warning(
            "All structure embeddings are invalid in %s; replacing them with zeros",
            source,
        )
        fill = np.zeros((mat.shape[1],), dtype=np.float32)
    mat[~valid] = fill
    logging.warning(
        "Imputed %d invalid structure embeddings from %s with the mean valid "
        "structure vector; examples=%s",
        len(bad),
        source,
        examples,
    )
    return mat, int(len(bad))


def _parse_lineage_taxids(value) -> list[str]:
    if isinstance(value, (list, tuple, set, np.ndarray)):
        raw_items = list(value)
    else:
        if value is None:
            return []
        try:
            if pd.isna(value):
                return []
        except Exception:
            pass

        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "[]", "''", '""'}:
            return []

        parsed = None
        try:
            parsed = ast.literal_eval(text)
        except Exception:
            parsed = None

        if isinstance(parsed, (list, tuple, set)):
            raw_items = list(parsed)
        else:
            raw_items = [part for part in re.split(r"[;,| ]+", text) if part]

    taxids = []
    for item in raw_items:
        if item is None:
            continue
        token = str(item).strip()
        if not token or token.lower() == "nan":
            continue
        taxids.append(token)
    return taxids


def _build_taxonomy_tokens(df_meta: pd.DataFrame) -> tuple[list[list[str]], dict]:
    enabled_columns: list[tuple[str, str]] = [
        ("host", "host_lca_lineage_taxids"),
        ("virus", "virus_lca_lineage_taxids"),
    ]

    token_rows: list[list[str]] = []
    for _, row in df_meta.iterrows():
        tokens: list[str] = []
        for prefix, col in enabled_columns:
            if col not in row.index:
                raise ValueError(f"Missing taxonomy feature column: {col}")
            for taxid in _parse_lineage_taxids(row[col]):
                tokens.append(f"{prefix}:{taxid}")
        token_rows.append(tokens)

    return token_rows, {
        "use_taxonomy_features": True,
        "use_host_lineage_taxids": True,
        "use_virus_lineage_taxids": True,
        "taxonomy_feature_columns": [col for _, col in enabled_columns],
        "taxonomy_feature_sources": [prefix for prefix, _ in enabled_columns],
        "taxonomy_feature_dim": None,
    }


def _load_npz_embeddings(
    emb_path: Path,
    use_structure: bool,
    embedding_key: str = "esm2",
):
    logging.info(f"Loading NPZ embeddings from {emb_path}")
    data = np.load(emb_path, allow_pickle=True)
    info = {
        "embedding_path": str(emb_path),
        "embedding_format": "npz",
        "use_structure": bool(use_structure),
        "source_rows": None,
        "source_unique_entries": None,
        "base_dim": None,
        "structure_dim": 0,
        "final_dim": None,
        "invalid_structure_rows_imputed": 0,
        "duplicate_embedding_rows_dropped": 0,
    }

    if "entries" not in data or embedding_key not in data:
        raise ValueError(
            f"NPZ missing required keys: 'entries' and {embedding_key!r}"
        )
    if use_structure and embedding_key != "esm2":
        raise ValueError(
            "--use-structure requires the primary NPZ key to be 'esm2'"
        )

    entries = np.array([str(e) for e in data["entries"]])
    mat = data[embedding_key].astype(np.float32)
    if embedding_key == "weighted_s_s":
        mat, invalid_count = _impute_invalid_structure_rows(
            entries,
            mat,
            f"{emb_path}:weighted_s_s",
        )
        info["invalid_structure_rows_imputed"] = invalid_count
    else:
        _validate_embedding_matrix(entries, mat, str(emb_path))
    info["source_rows"] = int(len(entries))
    info["source_unique_entries"] = int(len(set(entries.tolist())))
    info["base_dim"] = int(mat.shape[1])

    logging.info(
        "Loaded NPZ embeddings key=%s: N=%s, dim=%d",
        embedding_key,
        f"{mat.shape[0]:,}",
        mat.shape[1],
    )

    if use_structure:
        if "weighted_s_s" not in data:
            raise ValueError("Structure embeddings missing key 'weighted_s_s'")

        struct_mat = data["weighted_s_s"].astype(np.float32)
        info["structure_dim"] = int(struct_mat.shape[1]) if struct_mat.ndim == 2 else 0
        struct_mat, invalid_count = _impute_invalid_structure_rows(
            entries,
            struct_mat,
            f"{emb_path}:weighted_s_s",
        )
        info["invalid_structure_rows_imputed"] = invalid_count

        mat = np.concatenate([mat, struct_mat], axis=1).astype(np.float32)

        logging.info(
            f"Loaded concatenated ESM2+structure embeddings: "
            f"N={mat.shape[0]:,}, dim={mat.shape[1]}"
        )

    info["final_dim"] = int(mat.shape[1])
    return entries, mat, info


def _load_h5_embeddings(emb_path: Path, use_structure: bool):
    if use_structure:
        raise ValueError("--use-structure is only valid for NPZ ESMFold embeddings")

    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Loading HDF5 embeddings requires h5py in the training "
            "environment."
        ) from exc

    logging.info(f"Loading HDF5 embeddings from {emb_path}")
    info = {
        "embedding_path": str(emb_path),
        "embedding_format": "h5",
        "use_structure": bool(use_structure),
        "source_rows": None,
        "source_unique_entries": None,
        "base_dim": None,
        "structure_dim": 0,
        "final_dim": None,
        "invalid_structure_rows_imputed": 0,
        "duplicate_embedding_rows_dropped": 0,
    }
    with h5py.File(emb_path, "r") as h5:
        if "Entry" not in h5 or "embedding" not in h5:
            raise ValueError("HDF5 missing required datasets: 'Entry' and 'embedding'")

        entries = np.array([_decode_h5_string(x) for x in h5["Entry"][:]])
        mat = h5["embedding"][:].astype(np.float32)

    _validate_embedding_matrix(entries, mat, str(emb_path))
    info["source_rows"] = int(len(entries))
    info["source_unique_entries"] = int(len(set(entries.tolist())))
    info["base_dim"] = int(mat.shape[1])

    unique_entries, first_idx = np.unique(entries, return_index=True)
    if len(unique_entries) != len(entries):
        duplicate_rows = len(entries) - len(unique_entries)
        info["duplicate_embedding_rows_dropped"] = int(duplicate_rows)
        logging.warning(
            "HDF5 has duplicate entries; keeping first occurrence: "
            "duplicates=%d unique=%d rows=%d",
            duplicate_rows,
            len(unique_entries),
            len(entries),
        )
        order = np.sort(first_idx)
        entries = entries[order]
        mat = mat[order]

    logging.info(f"Loaded HDF5 embeddings: N={mat.shape[0]:,}, dim={mat.shape[1]}")
    info["final_dim"] = int(mat.shape[1])
    return entries, mat, info


def _merge_embedding_infos(primary: dict, extra: dict) -> dict:
    merged = dict(primary)
    merged["extra_embedding_info"] = extra
    merged["embedding_format"] = f"{primary.get('embedding_format')}+{extra.get('embedding_format')}"
    merged["embedding_path"] = primary.get("embedding_path")
    merged["extra_embedding_path"] = extra.get("embedding_path")
    merged["base_dim"] = int(primary.get("final_dim") or 0)
    merged["extra_dim"] = int(extra.get("final_dim") or 0)
    merged["final_dim"] = merged["base_dim"] + merged["extra_dim"]
    merged["invalid_structure_rows_imputed"] = int(
        primary.get("invalid_structure_rows_imputed") or 0
    ) + int(extra.get("invalid_structure_rows_imputed") or 0)
    merged["duplicate_embedding_rows_dropped"] = int(
        primary.get("duplicate_embedding_rows_dropped") or 0
    ) + int(extra.get("duplicate_embedding_rows_dropped") or 0)
    return merged


def _load_embedding_file(
    emb_path: Path,
    use_structure: bool,
    embedding_key: str | None = None,
):
    if emb_path.suffix == ".npz":
        return _load_npz_embeddings(
            emb_path,
            use_structure,
            embedding_key=embedding_key or "esm2",
        )
    if embedding_key is not None:
        raise ValueError(
            f"--extra-embeddings-key is only valid for NPZ files, not {emb_path}"
        )
    if emb_path.suffix in {".h5", ".hdf5"}:
        return _load_h5_embeddings(emb_path, use_structure)
    raise ValueError(f"Unsupported embeddings file suffix: {emb_path.suffix}")


def load_embeddings(
    emb_npz: str,
    df_meta: pd.DataFrame,
    use_structure: bool = False,
    extra_emb_npz: str | None = None,
    extra_embeddings_key: str | None = None,
    use_protein_properties: bool = False,
    protein_properties_fasta: str | None = None,
    use_taxonomy_features: bool = False,
    taxonomy_binarizer: MultiLabelBinarizer | None = None,
):
    """
    Load embeddings and align them with metadata.

    Supported inputs:
      - NPZ with entries/esm2 and optional weighted_s_s.
      - HDF5 with Entry/embedding, used for generic embedding sources such as
        OpenFold and ProtT5.
      - Optional second embedding file concatenated by Entry/cluster_id.
        For NPZ inputs, ``extra_embeddings_key`` selects a single matrix such
        as ``weighted_s_s`` without implicitly including ESM2.
      - Optional sequence-derived protein property features.

    Returns:
        df_meta_aligned
        X (np.ndarray)
    """

    # ============================================================
    # Load embeddings
    # ============================================================
    emb_path = Path(emb_npz)
    emb_entries, emb_mat, info = _load_embedding_file(emb_path, use_structure)

    entry_to_idx = {e: i for i, e in enumerate(emb_entries)}
    extra_entry_to_idx = None
    extra_mat = None

    if extra_emb_npz is not None:
        extra_entries, extra_mat, extra_info = _load_embedding_file(
            Path(extra_emb_npz),
            use_structure=False,
            embedding_key=extra_embeddings_key,
        )
        extra_entry_to_idx = {e: i for i, e in enumerate(extra_entries)}
        info = _merge_embedding_infos(info, extra_info)

    # ============================================================
    # Intersect metadata × embeddings
    # ============================================================
    df_meta["cluster_id"] = df_meta["cluster_id"].astype(str)

    meta_entries = set(df_meta["cluster_id"])
    emb_entries_set = set(entry_to_idx)
    if extra_entry_to_idx is not None:
        emb_entries_set &= set(extra_entry_to_idx)

    intersect = sorted(meta_entries & emb_entries_set)

    logging.info(
        f"🔗 Intersected entries: {len(intersect):,} "
        f"(meta={len(meta_entries):,}, emb={len(emb_entries_set):,})"
    )
    info["metadata_rows_before_embedding_filter"] = int(len(df_meta))
    info["metadata_unique_entries_before_embedding_filter"] = int(len(meta_entries))
    info["metadata_embedding_intersection_entries"] = int(len(intersect))

    if not intersect:
        raise ValueError("❌ No overlapping entries between metadata and embeddings")

    # filter metadata
    before_filter = len(df_meta)
    df_meta = df_meta[df_meta["cluster_id"].isin(intersect)].copy()
    dropped_meta = before_filter - len(df_meta)
    info["metadata_rows_dropped_no_embedding"] = int(dropped_meta)
    if dropped_meta:
        logging.warning(
            "Dropped %d metadata rows without usable embeddings", dropped_meta
        )

    # ============================================================
    # Build embedding matrix
    # ============================================================
    X_list = []

    for cid in df_meta["cluster_id"]:
        vec = emb_mat[entry_to_idx[cid]]
        if extra_entry_to_idx is not None:
            vec = np.concatenate([vec, extra_mat[extra_entry_to_idx[cid]]])
        X_list.append(vec)

    X = np.vstack(X_list).astype(np.float32)

    if use_protein_properties:
        props, prop_info = build_protein_property_matrix(
            df_meta,
            cluster_id_col="cluster_id",
            fasta_path=protein_properties_fasta,
        )
        X = np.concatenate([X, props], axis=1).astype(np.float32)
        info.update(prop_info)
        logging.info(
            "Added protein property features: dim=%d final_dim=%d",
            props.shape[1],
            X.shape[1],
        )
    else:
        info.update(
            {
                "use_protein_properties": False,
                "protein_properties_fasta": None,
                "protein_property_dim": 0,
                "protein_property_names": [],
                "protein_property_missing_sequences": 0,
                "protein_property_rows_imputed": 0,
            }
        )

    # ============================================================
    # Optional taxonomy features
    # ============================================================
    if use_taxonomy_features:
        token_rows, tax_info = _build_taxonomy_tokens(df_meta)
        if taxonomy_binarizer is None:
            taxonomy_binarizer = MultiLabelBinarizer(sparse_output=False)
            tax_mat = taxonomy_binarizer.fit_transform(token_rows)
        else:
            tax_mat = taxonomy_binarizer.transform(token_rows)

        if tax_mat.ndim == 1:
            tax_mat = tax_mat.reshape(-1, 1)

        tax_mat = tax_mat.astype(np.float32)
        if tax_mat.size:
            X = np.concatenate([X, tax_mat], axis=1).astype(np.float32)

        info.update(
            {
                **tax_info,
                "taxonomy_feature_dim": int(tax_mat.shape[1]),
                "taxonomy_feature_rows_imputed": 0,
                "taxonomy_feature_count": int(len(getattr(taxonomy_binarizer, "classes_", []))),
            }
        )
        df_meta.attrs["taxonomy_binarizer"] = taxonomy_binarizer
        logging.info(
            "Added taxonomy features: dim=%d final_dim=%d",
            tax_mat.shape[1],
            X.shape[1],
        )
    else:
        info.update(
            {
                "use_taxonomy_features": False,
                "use_host_lineage_taxids": False,
                "use_virus_lineage_taxids": False,
                "taxonomy_feature_columns": [],
                "taxonomy_feature_sources": [],
                "taxonomy_feature_dim": 0,
                "taxonomy_feature_count": 0,
                "taxonomy_feature_rows_imputed": 0,
            }
        )

    logging.info(f"🧠 Final feature matrix: {X.shape}")
    info["final_rows"] = int(X.shape[0])
    info["final_dim"] = int(X.shape[1])

    df_meta = df_meta.reset_index(drop=True)
    if use_taxonomy_features and taxonomy_binarizer is not None:
        df_meta.attrs["taxonomy_binarizer"] = taxonomy_binarizer
    df_meta.attrs["embedding_info"] = info
    return df_meta, X
