#!/usr/bin/env python3
"""Run the deposited ViPRA model on protein sequences.

The deposited final ViPRA model was trained on concatenated ESM2 and OpenFold-
derived embeddings. This wrapper generates the ESM2 block from a FASTA file and
generates or loads an OpenFold H5 feature block for the same sequence IDs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "final_vipra_model"
DEFAULT_OPENFOLD_SCRIPT = Path(__file__).resolve().parent / "openfold_embed.py"
DEFAULT_OPENFOLD_PARAMS = Path(__file__).resolve().parent / "openfold_params" / "params_model_1.npz"
DEFAULT_OPENFOLD_PYTHON = Path("python")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OPENFOLD_PACKAGE_DIR = DEFAULT_REPO_ROOT / "external" / "openfold"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate ESM2 embeddings from FASTA, combine them with matching "
            "OpenFold embeddings, and run the deposited ViPRA model."
        )
    )
    parser.add_argument("--fasta", required=True, type=Path, help="Input protein FASTA.")
    parser.add_argument(
        "--openfold-h5",
        type=Path,
        help=(
            "Optional precomputed H5 file with OpenFold embeddings for the FASTA IDs. "
            "If omitted, OpenFold embeddings are generated from the FASTA first."
        ),
    )
    parser.add_argument(
        "--model-dir",
        default=DEFAULT_MODEL_DIR,
        type=Path,
        help="Directory containing model.joblib, label_binarizer.joblib and thresholds.csv.",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--esm2-npz",
        type=Path,
        help=(
            "Optional precomputed ESM2 NPZ with entries and esm2 arrays. If omitted, "
            "embeddings are computed from --fasta."
        ),
    )
    parser.add_argument(
        "--esm2-model",
        default="esm2_t36_3B_UR50D",
        help="ESM model name understood by fair-esm.",
    )
    parser.add_argument("--device", default="auto", help="cuda, cpu or auto.")
    parser.add_argument("--max-tokens", default=12000, type=int, help="ESM2 token batch budget.")
    parser.add_argument(
        "--openfold-python",
        default=os.environ.get("VIPRA_OPENFOLD_PYTHON", str(DEFAULT_OPENFOLD_PYTHON)),
        type=Path,
        help=(
            "Python executable for the OpenFold environment. Defaults to python, "
            "or VIPRA_OPENFOLD_PYTHON when that environment variable is set."
        ),
    )
    parser.add_argument(
        "--openfold-script",
        default=DEFAULT_OPENFOLD_SCRIPT,
        type=Path,
        help="OpenFold embedding extraction script.",
    )
    parser.add_argument(
        "--openfold-param-path",
        default=DEFAULT_OPENFOLD_PARAMS,
        type=Path,
        help="OpenFold JAX parameter NPZ used by the embedding script.",
    )
    parser.add_argument(
        "--openfold-package-dir",
        default=os.environ.get("VIPRA_OPENFOLD_PACKAGE_DIR", str(DEFAULT_OPENFOLD_PACKAGE_DIR)),
        type=Path,
        help="Path to an OpenFold checkout containing the openfold Python package.",
    )
    parser.add_argument(
        "--openfold-device",
        default="cuda:0",
        help="Device passed to the OpenFold embedding script.",
    )
    parser.add_argument("--max-msa-clusters", type=int, default=None)
    parser.add_argument("--max-extra-msa", type=int, default=None)
    parser.add_argument("--query-crop-size", type=int, default=None)
    parser.add_argument("--top-k", default=10, type=int, help="Number of top labels to report.")
    parser.add_argument(
        "--store-fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Store generated ESM2 embeddings as float16 in the NPZ output.",
    )
    return parser.parse_args()


def read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    name: str | None = None
    chunks: list[str] = []
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    records.append((name, "".join(chunks)))
                name = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.replace(" ", "").upper())
    if name is not None:
        records.append((name, "".join(chunks)))
    if not records:
        raise ValueError(f"No FASTA records found in {path}")
    ids = [seq_id for seq_id, _ in records]
    seen: set[str] = set()
    duplicated: set[str] = set()
    for seq_id in ids:
        if seq_id in seen:
            duplicated.add(seq_id)
        seen.add(seq_id)
    if duplicated:
        raise ValueError(f"Duplicate FASTA IDs are not supported: {sorted(duplicated)[:5]}")
    return records


def batches_by_token_budget(records: list[tuple[str, str]], max_tokens: int) -> Iterable[list[tuple[str, str]]]:
    batch: list[tuple[str, str]] = []
    used = 0
    for seq_id, seq in records:
        tokens = len(seq) + 2
        if batch and used + tokens > max_tokens:
            yield batch
            batch = []
            used = 0
        batch.append((seq_id, seq))
        used += tokens
    if batch:
        yield batch


def compute_esm2_embeddings(
    records: list[tuple[str, str]],
    model_name: str,
    device: str,
    max_tokens: int,
    store_fp16: bool,
) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from esm import pretrained

    model, alphabet = pretrained.load_model_and_alphabet(model_name)
    model.eval().to(device)
    converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers
    chunks: list[np.ndarray] = []

    use_autocast = device.startswith("cuda")
    with torch.no_grad():
        for batch in batches_by_token_budget(records, max_tokens=max_tokens):
            labels_and_sequences = [(seq_id, seq) for seq_id, seq in batch]
            _, _, tokens = converter(labels_and_sequences)
            tokens = tokens.to(device)
            pad = (-tokens.shape[1]) % 8
            if pad:
                tokens = F.pad(tokens, (0, pad), value=alphabet.padding_idx)

            if use_autocast:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    output = model(tokens, repr_layers=[repr_layer], return_contacts=False)
            else:
                output = model(tokens, repr_layers=[repr_layer], return_contacts=False)

            pooled = output["representations"][repr_layer].mean(dim=1)
            if store_fp16:
                pooled = pooled.half()
            chunks.append(pooled.cpu().numpy())

    return np.concatenate(chunks, axis=0)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_esm2_npz(path: Path, expected_ids: list[str]) -> np.ndarray:
    with np.load(path, allow_pickle=True) as data:
        entries = [str(x) for x in data["entries"]]
        embeddings = data["esm2"]
    lookup = {entry: i for i, entry in enumerate(entries)}
    missing = [seq_id for seq_id in expected_ids if seq_id not in lookup]
    if missing:
        raise ValueError(f"ESM2 NPZ is missing {len(missing)} FASTA IDs, e.g. {missing[:5]}")
    return embeddings[[lookup[seq_id] for seq_id in expected_ids]]


def load_openfold_h5(path: Path, expected_ids: list[str]) -> np.ndarray:
    import h5py

    with h5py.File(path, "r") as handle:
        entries = [
            entry.decode() if isinstance(entry, bytes) else str(entry)
            for entry in handle["Entry"][:]
        ]
        embeddings = handle["embedding"][:]
    lookup = {entry: i for i, entry in enumerate(entries)}
    missing = [seq_id for seq_id in expected_ids if seq_id not in lookup]
    if missing:
        raise ValueError(f"OpenFold H5 is missing {len(missing)} FASTA IDs, e.g. {missing[:5]}")
    return embeddings[[lookup[seq_id] for seq_id in expected_ids]]


def write_openfold_single_sequence_inputs(
    records: list[tuple[str, str]],
    output_dir: Path,
) -> tuple[Path, Path]:
    tree_root = output_dir / "openfold_single_sequence_inputs"
    id_list = output_dir / "openfold_sequence_ids.txt"
    tree_root.mkdir(parents=True, exist_ok=True)

    with id_list.open("w") as ids:
        for seq_id, seq in records:
            ids.write(seq_id + "\n")
            seq_dir = tree_root / seq_id
            seq_dir.mkdir(parents=True, exist_ok=True)
            (seq_dir / f"{seq_id}.fasta").write_text(f">{seq_id}\n{seq}\n")

    return id_list, tree_root


def generate_openfold_embeddings(
    records: list[tuple[str, str]],
    output_dir: Path,
    openfold_python: Path,
    openfold_script: Path,
    openfold_param_path: Path,
    openfold_package_dir: Path,
    openfold_device: str,
    max_msa_clusters: int | None,
    max_extra_msa: int | None,
    query_crop_size: int | None,
) -> Path:
    if openfold_python != Path("python") and not openfold_python.exists():
        raise FileNotFoundError(f"OpenFold Python executable not found: {openfold_python}")
    if not openfold_script.exists():
        raise FileNotFoundError(f"OpenFold embedding script not found: {openfold_script}")
    if not openfold_param_path.exists():
        raise FileNotFoundError(f"OpenFold parameter file not found: {openfold_param_path}")
    if not openfold_package_dir.exists():
        raise FileNotFoundError(f"OpenFold package directory not found: {openfold_package_dir}")

    id_list, tree_root = write_openfold_single_sequence_inputs(records, output_dir)
    openfold_output = output_dir / "openfold_embeddings.h5"

    command = [
        str(openfold_python),
        str(openfold_script),
        "--id-list",
        str(id_list),
        "--tree-root",
        str(tree_root),
        "--output",
        str(openfold_output),
        "--model-device",
        openfold_device,
        "--jax-param-path",
        str(openfold_param_path),
    ]
    if max_msa_clusters is not None:
        command.extend(["--max-msa-clusters", str(max_msa_clusters)])
    if max_extra_msa is not None:
        command.extend(["--max-extra-msa", str(max_extra_msa)])
    if query_crop_size is not None:
        command.extend(["--query-crop-size", str(query_crop_size)])

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(openfold_package_dir)
        if not existing_pythonpath
        else str(openfold_package_dir) + os.pathsep + existing_pythonpath
    )
    subprocess.run(command, check=True, env=env)
    return openfold_output


def load_thresholds(path: Path, labels: np.ndarray) -> np.ndarray:
    thresholds = pd.read_csv(path)
    threshold_by_label = dict(zip(thresholds["label"], thresholds["threshold"]))
    missing = [label for label in labels if label not in threshold_by_label]
    if missing:
        raise ValueError(f"thresholds.csv is missing {len(missing)} labels, e.g. {missing[:5]}")
    return np.array([threshold_by_label[label] for label in labels], dtype=np.float32)


def positive_class_probabilities(model, features: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(features)
    if isinstance(probabilities, list):
        return np.vstack([p[:, 1] for p in probabilities]).T
    if probabilities.ndim == 3:
        return probabilities[:, :, 1]
    return probabilities


def write_outputs(
    output_dir: Path,
    sequence_ids: list[str],
    labels: np.ndarray,
    scores: np.ndarray,
    thresholds: np.ndarray,
    top_k: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    top_rows = []
    threshold_rows = []

    for row_index, seq_id in enumerate(sequence_ids):
        order = np.argsort(scores[row_index])[::-1]
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        for label_index, label in enumerate(labels):
            score = float(scores[row_index, label_index])
            threshold = float(thresholds[label_index])
            above = score >= threshold
            row = {
                "sequence_id": seq_id,
                "go_term": label,
                "score": score,
                "decision_threshold": threshold,
                "above_threshold": above,
                "rank": int(ranks[label_index]),
            }
            rows.append(row)
            if above:
                threshold_rows.append(row)
        for label_index in order[:top_k]:
            top_rows.append(
                {
                    "sequence_id": seq_id,
                    "rank": int(ranks[label_index]),
                    "go_term": labels[label_index],
                    "score": float(scores[row_index, label_index]),
                    "decision_threshold": float(thresholds[label_index]),
                    "above_threshold": bool(scores[row_index, label_index] >= thresholds[label_index]),
                }
            )

    pd.DataFrame(rows).to_csv(output_dir / "all_label_scores.csv", index=False)
    pd.DataFrame(top_rows).to_csv(output_dir / "top_predictions.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(output_dir / "thresholded_predictions.csv", index=False)


def main() -> None:
    import joblib

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = read_fasta(args.fasta)
    sequence_ids = [seq_id for seq_id, _ in records]
    pd.DataFrame({"sequence_id": sequence_ids, "sequence": [seq for _, seq in records]}).to_csv(
        args.output_dir / "query_sequences.tsv", sep="\t", index=False
    )

    if args.esm2_npz:
        esm2 = load_esm2_npz(args.esm2_npz, sequence_ids)
        esm2_path = args.esm2_npz
    else:
        esm2 = compute_esm2_embeddings(
            records,
            model_name=args.esm2_model,
            device=resolve_device(args.device),
            max_tokens=args.max_tokens,
            store_fp16=args.store_fp16,
        )
        esm2_path = args.output_dir / "esm2_embeddings.npz"
        np.savez_compressed(esm2_path, entries=np.array(sequence_ids), esm2=esm2)

    if args.openfold_h5:
        openfold_h5 = args.openfold_h5
    else:
        openfold_h5 = generate_openfold_embeddings(
            records,
            args.output_dir,
            args.openfold_python,
            args.openfold_script,
            args.openfold_param_path,
            args.openfold_package_dir,
            args.openfold_device,
            args.max_msa_clusters,
            args.max_extra_msa,
            args.query_crop_size,
        )

    openfold = load_openfold_h5(openfold_h5, sequence_ids)
    features = np.hstack([esm2, openfold]).astype(np.float32, copy=False)

    model = joblib.load(args.model_dir / "model.joblib")
    label_binarizer = joblib.load(args.model_dir / "label_binarizer.joblib")
    labels = label_binarizer.classes_
    thresholds = load_thresholds(args.model_dir / "thresholds.csv", labels)

    expected_features = getattr(model, "n_features_in_", None)
    if expected_features is not None and features.shape[1] != expected_features:
        raise ValueError(
            f"Feature matrix has {features.shape[1]} columns, but the model expects "
            f"{expected_features}. Check that the OpenFold H5 was generated with the "
            "same representation used for the deposited final model."
        )

    scores = positive_class_probabilities(model, features)
    write_outputs(args.output_dir, sequence_ids, labels, scores, thresholds, args.top_k)

    metadata = {
        "fasta": str(args.fasta),
        "model_dir": str(args.model_dir),
        "esm2_npz": str(esm2_path),
        "openfold_h5": str(openfold_h5),
        "n_sequences": len(sequence_ids),
        "n_labels": int(len(labels)),
        "feature_shape": list(features.shape),
        "outputs": [
            "query_sequences.tsv",
            "esm2_embeddings.npz" if not args.esm2_npz else None,
            "all_label_scores.csv",
            "top_predictions.csv",
            "thresholded_predictions.csv",
        ],
    }
    metadata["outputs"] = [item for item in metadata["outputs"] if item is not None]
    (args.output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
