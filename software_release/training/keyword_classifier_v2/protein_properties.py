from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd


AA_ORDER = tuple("ACDEFGHIKLMNPQRSTVWY")
PROPERTY_NAMES = (
    "seq_len_log1p",
    "molecular_weight_log1p",
    "isoelectric_point",
    "aromaticity",
    "instability_index",
    "gravy",
    "charge_at_ph7",
    "helix_fraction",
    "turn_fraction",
    "sheet_fraction",
) + tuple(f"aa_frac_{aa}" for aa in AA_ORDER)


def _parse_fasta(path: str | Path) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    current_id: str | None = None
    path = Path(path)

    with path.open() as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                current_id = line[1:].split()[0]
                if current_id:
                    seqs.setdefault(current_id, [])
                continue
            if current_id is not None:
                seqs[current_id].append(line)

    return {seq_id: "".join(parts) for seq_id, parts in seqs.items()}


def _sequence_from_metadata(row: pd.Series, sequence_columns: tuple[str, ...]) -> str | None:
    for col in sequence_columns:
        if col not in row.index:
            continue
        value = row[col]
        if pd.isna(value):
            continue
        seq = str(value).strip()
        if seq and seq.lower() != "nan":
            return seq
    return None


def _compute_one(seq: str) -> list[float]:
    seq = "".join(ch for ch in str(seq).upper() if ch in AA_ORDER)
    if not seq:
        return [np.nan] * len(PROPERTY_NAMES)

    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
    except ImportError as exc:
        raise ImportError(
            "Protein property features require Biopython. Install biopython or "
            "run without --use-protein-properties."
        ) from exc

    try:
        pa = ProteinAnalysis(seq)
        helix, turn, sheet = pa.secondary_structure_fraction()
        aa_counts = {aa: seq.count(aa) for aa in AA_ORDER}
        length = len(seq)
        return [
            float(np.log1p(length)),
            float(np.log1p(pa.molecular_weight())),
            float(pa.isoelectric_point()),
            float(pa.aromaticity()),
            float(pa.instability_index()),
            float(pa.gravy()),
            float(pa.charge_at_pH(7.0)),
            float(helix),
            float(turn),
            float(sheet),
            *[float(aa_counts[aa] / length) for aa in AA_ORDER],
        ]
    except Exception:
        return [np.nan] * len(PROPERTY_NAMES)


def build_protein_property_matrix(
    df_meta: pd.DataFrame,
    cluster_id_col: str = "cluster_id",
    fasta_path: str | None = None,
    sequence_columns: tuple[str, ...] = ("Sequence", "sequence", "sequences"),
) -> tuple[np.ndarray, dict]:
    sequences_by_id = _parse_fasta(fasta_path) if fasta_path is not None else {}

    rows = []
    missing = 0
    for _, row in df_meta.iterrows():
        cluster_id = str(row[cluster_id_col])
        seq = sequences_by_id.get(cluster_id)
        if seq is None:
            seq = _sequence_from_metadata(row, sequence_columns)
        if seq is None:
            missing += 1
            rows.append([np.nan] * len(PROPERTY_NAMES))
        else:
            rows.append(_compute_one(seq))

    props = np.asarray(rows, dtype=np.float32)
    invalid = ~np.isfinite(props).all(axis=1)

    if props.shape[0] == 0:
        raise ValueError("Cannot build protein properties for an empty metadata frame")

    finite_cols = np.isfinite(props)
    col_counts = finite_cols.sum(axis=0)
    col_sums = np.where(finite_cols, props, 0.0).sum(axis=0)
    col_means = np.divide(
        col_sums,
        col_counts,
        out=np.zeros(props.shape[1], dtype=np.float32),
        where=col_counts > 0,
    ).astype(np.float32)
    props = np.where(finite_cols, props, col_means).astype(np.float32)

    info = {
        "use_protein_properties": True,
        "protein_properties_fasta": str(fasta_path) if fasta_path is not None else None,
        "protein_property_dim": int(props.shape[1]),
        "protein_property_names": list(PROPERTY_NAMES),
        "protein_property_missing_sequences": int(missing),
        "protein_property_rows_imputed": int(invalid.sum()),
    }

    if missing:
        logging.warning(
            "Missing sequences for %d/%d rows while building protein properties; "
            "features were mean-imputed",
            missing,
            len(df_meta),
        )
    if int(invalid.sum()) == len(df_meta):
        raise ValueError(
            "All protein property rows are invalid. Provide a matching "
            "--protein-properties-fasta or a metadata sequence column."
        )

    return props, info
