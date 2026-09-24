#!/usr/bin/env python3
from pathlib import Path
import logging
import os
import random
import tarfile
from typing import List, Tuple

import click
import h5py
import numpy as np
import torch

from openfold.config import model_config
from openfold.data import feature_pipeline, parsers
from openfold.data.data_pipeline import make_msa_features, make_sequence_features
from openfold.model.model import AlphaFold
from openfold.np import residue_constants
from openfold.np import protein
from openfold.utils.import_weights import import_jax_weights_, import_openfold_weights_
from openfold.utils.tensor_utils import tensor_tree_map


def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    return logging.getLogger("openfold")


def parse_msa_text(text: str) -> List[Tuple[str, str]]:
    rows = []
    header = None
    seq = []

    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            if header:
                rows.append((header, "".join(seq)))
            header = line[1:].split()[0]
            seq = []
        elif line:
            seq.append(line)

    if header:
        rows.append((header, "".join(seq)))

    return rows


def read_msa(path: Path) -> List[Tuple[str, str]]:
    return parse_msa_text(read_text(path))


def read_text(path: Path) -> str:
    with open(path) as f:
        return f.read()


def read_fasta_prefix(path: Path, max_records: int) -> str:
    records = []
    current = []

    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                if current:
                    records.append("".join(current))
                    if len(records) >= max_records:
                        break
                current = [line]
            elif current:
                current.append(line)

        if current and len(records) < max_records:
            records.append("".join(current))

    return "".join(records)


def read_text_from_archive(archive: Path, member_names: list[str]) -> tuple[str, str] | None:
    with tarfile.open(archive, "r:gz") as tar:
        members = {member.name.lstrip("./"): member for member in tar.getmembers()}
        for member_name in member_names:
            member = members.get(member_name)
            if member is None or not member.isfile():
                continue

            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            return member_name, extracted.read().decode("utf-8")

    return None


def find_msa_text(tree_root: Path, cid: str) -> tuple[str, str] | None:
    cluster_dir = tree_root / cid
    for path in [
        cluster_dir / f"{cid}.a3m",
        cluster_dir / f"{cid}.aln",
        cluster_dir / f"{cid}.faa",
        cluster_dir / f"{cid}.fasta",
        cluster_dir / f"{cid}.fa",
    ]:
        if path.exists() and path.stat().st_size > 0:
            if path.suffix in {".faa", ".fasta", ".fa"}:
                max_records = int(os.environ.get("OPENFOLD_MAX_FASTA_ROWS", "8192"))
                return path.name, read_fasta_prefix(path, max_records)
            return path.name, read_text(path)

    archive = tree_root / f"{cid}.tar.gz"
    if archive.exists():
        return read_text_from_archive(
            archive,
            [
                f"{cid}/{cid}.a3m",
                f"{cid}/{cid}.aln",
                f"{cid}/{cid}.faa",
                f"{cid}/{cid}.fasta",
                f"{cid}/{cid}.fa",
                f"{cid}.a3m",
                f"{cid}.aln",
                f"{cid}.faa",
                f"{cid}.fasta",
                f"{cid}.fa",
            ],
        )

    return None


VALID_MSA_RESIDUES = set("ARNDCQEGHILKMFPSTWYVBZXJUO-")
AMBIGUOUS_TO_X = str.maketrans({"J": "X", "U": "X", "O": "X"})


def normalize_msa_sequence(seq: str) -> str:
    seq = seq.strip().upper().translate(AMBIGUOUS_TO_X)
    normalized = []
    for aa in seq:
        normalized.append(aa if aa in VALID_MSA_RESIDUES else "X")
    return "".join(normalized)


def standardize_msa_rows(
    msa_rows: List[Tuple[str, str]],
) -> tuple[List[Tuple[str, str]], dict[str, int]]:
    if not msa_rows:
        raise ValueError("MSA is empty")

    standardized = []
    seen = set()
    duplicate_count = 0

    for idx, (header, seq) in enumerate(msa_rows):
        norm_seq = normalize_msa_sequence(seq)
        if not norm_seq:
            raise ValueError(f"Alignment row {header} is empty after normalization")

        if idx == 0:
            standardized.append((header, norm_seq))
            seen.add(norm_seq)
            continue

        if norm_seq == standardized[0][1]:
            duplicate_count += 1
            continue

        if norm_seq in seen:
            duplicate_count += 1
            continue

        standardized.append((header, norm_seq))
        seen.add(norm_seq)

    return standardized, {"duplicates_removed": duplicate_count}


def standardize_msa_object(
    msa_obj: parsers.Msa,
) -> tuple[parsers.Msa, dict[str, int]]:
    if not msa_obj.sequences:
        raise ValueError("MSA is empty")

    sequences = []
    deletion_matrix = []
    descriptions = []
    seen = set()
    duplicate_count = 0

    for idx, (seq, dels, desc) in enumerate(
        zip(msa_obj.sequences, msa_obj.deletion_matrix, msa_obj.descriptions)
    ):
        norm_seq = normalize_msa_sequence(seq)
        if not norm_seq:
            raise ValueError(f"Alignment row {desc} is empty after normalization")

        if idx > 0 and set(norm_seq) == {"-"}:
            continue

        if idx > 0 and (norm_seq == sequences[0] or norm_seq in seen):
            duplicate_count += 1
            continue

        sequences.append(norm_seq)
        deletion_matrix.append(list(dels))
        descriptions.append(desc)
        seen.add(norm_seq)

    return (
        parsers.Msa(
            sequences=sequences,
            deletion_matrix=deletion_matrix,
            descriptions=descriptions,
        ),
        {"duplicates_removed": duplicate_count},
    )


def aligned_fasta_to_msa(
    msa_rows: List[Tuple[str, str]],
    drop_length_mismatches: bool = False,
) -> tuple[parsers.Msa, dict[str, int]]:
    if not msa_rows:
        raise ValueError("MSA is empty")

    query = msa_rows[0][1]
    if not query:
        raise ValueError("Query sequence is empty")

    query_len = len(query)
    length_mismatch_rows = 0
    length_filtered_rows = []
    for idx, (header, seq) in enumerate(msa_rows):
        if len(seq) == query_len:
            length_filtered_rows.append((header, seq))
            continue

        length_mismatch_rows += 1
        if idx == 0 or not drop_length_mismatches:
            raise ValueError(
                f"Alignment row {header} has length {len(seq)}; expected {query_len}"
            )

    msa_rows = length_filtered_rows
    keep_columns = [i for i, aa in enumerate(query) if aa != "-"]
    if not keep_columns:
        raise ValueError("Query sequence contains only gap columns")

    sequences = []
    deletion_matrix = []
    descriptions = []
    dropped_all_gap_rows = 0

    for idx, (header, seq) in enumerate(msa_rows):
        aligned_sequence = "".join(seq[i] for i in keep_columns)
        if idx > 0 and set(aligned_sequence) == {"-"}:
            dropped_all_gap_rows += 1
            continue

        deletion_vec = []
        deletion_count = 0
        for seq_res, query_res in zip(seq, query):
            if seq_res != "-" or query_res != "-":
                if query_res == "-":
                    deletion_count += 1
                else:
                    deletion_vec.append(deletion_count)
                    deletion_count = 0

        sequences.append(aligned_sequence)
        deletion_matrix.append(deletion_vec)
        descriptions.append(header)

    msa = parsers.Msa(
        sequences=sequences,
        deletion_matrix=deletion_matrix,
        descriptions=descriptions,
    )
    return msa, {
        "all_gap_rows_removed": dropped_all_gap_rows,
        "length_mismatch_rows_removed": length_mismatch_rows,
    }


def load_msa_from_text(source_name: str, text: str) -> tuple[parsers.Msa, dict[str, int]]:
    if source_name.endswith(".a3m"):
        msa_obj = parsers.parse_a3m(text)
        msa_obj, msa_stats = standardize_msa_object(msa_obj)
        return msa_obj, {
            "source_format": "a3m",
            "duplicates_removed": msa_stats["duplicates_removed"],
            "all_gap_rows_removed": 0,
            "length_mismatch_rows_removed": 0,
        }

    msa_rows = parse_msa_text(text)
    msa_rows, msa_stats = standardize_msa_rows(msa_rows)
    is_unaligned_fasta = source_name.endswith((".faa", ".fasta", ".fa"))
    msa_obj, msa_parse_stats = aligned_fasta_to_msa(
        msa_rows,
        drop_length_mismatches=is_unaligned_fasta,
    )
    return msa_obj, {
        "source_format": "fasta" if is_unaligned_fasta else "aln",
        "duplicates_removed": msa_stats["duplicates_removed"],
        "all_gap_rows_removed": msa_parse_stats["all_gap_rows_removed"],
        "length_mismatch_rows_removed": msa_parse_stats[
            "length_mismatch_rows_removed"
        ],
    }


def load_msa(path: Path) -> tuple[parsers.Msa, dict[str, int]]:
    return load_msa_from_text(path.name, read_text(path))


def empty_placeholder_template_features(num_templates: int, num_res: int):
    return {
        "template_aatype": np.zeros((num_templates, num_res), dtype=np.int64),
        "template_all_atom_mask": np.zeros(
            (num_templates, num_res, residue_constants.atom_type_num),
            dtype=np.float32,
        ),
        "template_all_atom_positions": np.zeros(
            (num_templates, num_res, residue_constants.atom_type_num, 3),
            dtype=np.float32,
        ),
        "template_domain_names": np.zeros([num_templates], dtype=object),
        "template_sequence": np.zeros([num_templates], dtype=object),
        "template_sum_probs": np.zeros([num_templates, 1], dtype=np.float32),
    }


def msa_to_feature_dict(msa_obj: parsers.Msa):
    if not msa_obj.sequences:
        raise ValueError("MSA is empty")

    query = msa_obj.sequences[0]
    feature_dict = {}
    feature_dict.update(make_sequence_features(query, "query", len(query)))
    feature_dict.update(make_msa_features([msa_obj]))
    return feature_dict


def process_feature_dict(feature_dict, processor, device: str):
    processed = processor.process_features(feature_dict, mode="predict")
    out = {}
    for k, v in processed.items():
        if isinstance(v, np.ndarray):
            if np.issubdtype(v.dtype, np.integer):
                out[k] = torch.as_tensor(v, device=device, dtype=torch.long)
            elif np.issubdtype(v.dtype, np.floating):
                out[k] = torch.as_tensor(v, device=device, dtype=torch.float32)
            elif np.issubdtype(v.dtype, np.bool_):
                out[k] = torch.as_tensor(v, device=device, dtype=torch.bool)
            else:
                out[k] = torch.as_tensor(np.asarray(v), device=device)
        else:
            out[k] = torch.as_tensor(v, device=device)
    return out


def get_processed_msa_tokens(processed_feature_dict):
    if "msa" in processed_feature_dict:
        msa_tokens = processed_feature_dict["msa"]
        if msa_tokens.ndim == 3:
            return msa_tokens[..., -1]
        if msa_tokens.ndim == 2:
            return msa_tokens
        raise ValueError(f"Unexpected processed msa shape: {tuple(msa_tokens.shape)}")

    if "msa_feat" not in processed_feature_dict:
        raise KeyError(
            f"Processed feature dict is missing both 'msa' and 'msa_feat'. "
            f"Available keys: {sorted(processed_feature_dict)}"
        )

    msa_feat = processed_feature_dict["msa_feat"]
    if msa_feat.ndim < 3:
        raise ValueError(
            f"Unexpected processed msa_feat shape: {tuple(msa_feat.shape)}"
        )

    # The feature pipeline stacks recycling iterations on the last axis.
    # Recover residue tokens for the final recycle from the one-hot MSA block.
    if msa_feat.ndim >= 4:
        msa_feat = msa_feat[..., -1]

    if msa_feat.shape[-1] < 23:
        raise ValueError(
            f"Processed msa_feat last dimension is too small to decode tokens: "
            f"{tuple(msa_feat.shape)}"
        )

    return msa_feat[..., :23].argmax(dim=-1).to(dtype=torch.long)


def msa_attention_pool(msa_rep: torch.Tensor, msa_tokens: torch.Tensor):
    tokens = msa_tokens.cpu().numpy()
    num_res = tokens.shape[1]

    entropies = []
    for i in range(num_res):
        col = tokens[:, i]
        _, counts = np.unique(col, return_counts=True)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log(probs + 1e-8))
        entropies.append(entropy)

    weights = np.exp(-np.array(entropies, dtype=np.float32))
    weights = weights / weights.sum()
    weights = torch.as_tensor(
        weights, device=msa_rep.device, dtype=msa_rep.dtype
    ).unsqueeze(-1)

    weighted_msa = (msa_rep * weights.unsqueeze(0)).sum(dim=0)
    return weighted_msa.mean(dim=0)


def pair_attention_pool(pair_rep: torch.Tensor):
    scores = pair_rep.norm(dim=-1)
    denom = scores.sum()
    if denom.item() == 0:
        weights = torch.full_like(scores, 1.0 / scores.numel())
    else:
        weights = scores / denom
    return (pair_rep * weights.unsqueeze(-1)).sum(dim=(0, 1))


@torch.no_grad()
def extract_embedding_from_output(model_output, raw_msa_tokens):
    msa_rep = model_output["msa"]
    pair_rep = model_output["pair"]

    msa_emb = msa_attention_pool(msa_rep, raw_msa_tokens)
    pair_emb = pair_attention_pool(pair_rep)
    return torch.cat([msa_emb, pair_emb]).cpu().numpy()


@torch.no_grad()
def predict_structure_from_output(processed_feature_dict, model_output):
    processed_feature_dict = tensor_tree_map(
        lambda x: x.detach().cpu().numpy(), processed_feature_dict
    )
    model_output = tensor_tree_map(lambda x: x.detach().cpu().numpy(), model_output)
    b_factors = model_output["plddt"][:, None] * model_output["final_atom_mask"]
    unrelaxed_protein = protein.from_prediction(
        processed_feature_dict,
        model_output,
        b_factors=b_factors,
    )
    return unrelaxed_protein


@torch.no_grad()
def run_model(model, processed_feature_dict, raw_msa_tokens):
    out = model(processed_feature_dict)
    emb = extract_embedding_from_output(out, raw_msa_tokens)
    return out, emb


def append_h5(path: Path, rows):
    entries = np.array([r["Entry"] for r in rows], dtype=object)
    embs = np.vstack([r["embedding"] for r in rows]).astype(np.float32)

    mode = "a" if path.exists() else "w"
    with h5py.File(path, mode) as h5:
        old = len(h5["Entry"]) if "Entry" in h5 else 0
        new = old + len(rows)

        def ensure(name, shape, dtype):
            if name not in h5:
                return h5.create_dataset(
                    name,
                    shape=shape,
                    maxshape=(None,) + shape[1:],
                    dtype=dtype,
                    compression="gzip",
                    compression_opts=1,
                )
            return h5[name]

        ds_e = ensure("Entry", (old,), h5py.string_dtype())
        ds_e.resize((new,))
        ds_e[old:new] = entries

        ds_emb = ensure("embedding", (old, embs.shape[1]), np.float32)
        ds_emb.resize((new, embs.shape[1]))
        ds_emb[old:new] = embs


def resolve_output_h5(output: Path) -> Path:
    if output.suffix == ".h5":
        output.parent.mkdir(parents=True, exist_ok=True)
        return output

    output.mkdir(parents=True, exist_ok=True)
    return output / "openfold_embeddings.h5"


def resolve_output_pdb_dir(output: Path) -> Path:
    if output.suffix == ".h5":
        return output.parent / "pdbs"
    return output / "pdbs"


def default_jax_params_path(config_preset: str) -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "openfold" / "resources" / "params" / f"params_{config_preset}.npz"


def load_model(
    config,
    config_preset: str,
    model_device: str,
    jax_param_path: Path | None,
    openfold_checkpoint_path: Path | None,
):
    model = AlphaFold(config).eval()

    if jax_param_path is not None:
        import_jax_weights_(model, str(jax_param_path), version=config_preset)
    elif openfold_checkpoint_path is not None:
        state = torch.load(openfold_checkpoint_path, map_location="cpu")
        if "ema" in state:
            state = state["ema"]["params"]
        import_openfold_weights_(model, state)
    else:
        raise ValueError("A JAX params path or OpenFold checkpoint path is required")

    return model.to(model_device)


def normalize_model_device(model_device: str) -> str:
    if model_device == "cuda":
        return "cuda:0"
    return model_device


@click.command()
@click.option("--id-list", required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--tree-root", required=True, type=click.Path(path_type=Path, exists=True))
@click.option("--output", required=True, type=click.Path(path_type=Path))
@click.option("--start", default=0, type=int)
@click.option("--end", default=None, type=int)
@click.option("--config-preset", default="model_1", show_default=True)
@click.option("--model-device", default="cuda", show_default=True)
@click.option("--jax-param-path", type=click.Path(path_type=Path), default=None)
@click.option("--openfold-checkpoint-path", type=click.Path(path_type=Path), default=None)
@click.option("--max-msa-clusters", type=int, default=None)
@click.option("--max-extra-msa", type=int, default=None)
@click.option("--query-crop-size", type=int, default=None)
@click.option("--feature-seed", default=0, type=int, show_default=True)
@click.option(
    "--write-pdb/--no-write-pdb",
    default=False,
    show_default=True,
    help="Write unrelaxed PDB predictions alongside the embedding HDF5 output.",
)
def main(
    id_list: Path,
    tree_root: Path,
    output: Path,
    start: int,
    end: int | None,
    config_preset: str,
    model_device: str,
    jax_param_path: Path | None,
    openfold_checkpoint_path: Path | None,
    max_msa_clusters: int | None,
    max_extra_msa: int | None,
    query_crop_size: int | None,
    feature_seed: int,
    write_pdb: bool,
):
    logger = setup_logger()
    model_device = normalize_model_device(model_device)

    random.seed(feature_seed)
    np.random.seed(feature_seed)
    torch.manual_seed(feature_seed)

    if model_device.startswith("cuda") and not torch.cuda.is_available():
        raise click.ClickException("CUDA requested but no GPU is available")

    logger.info(
        "Torch environment: cuda_available=%s torch_cuda=%s requested_device=%s visible_devices=%s",
        torch.cuda.is_available(),
        torch.version.cuda,
        model_device,
        os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
    )
    if torch.cuda.is_available():
        logger.info(
            "CUDA devices: count=%d current=%d name=%s",
            torch.cuda.device_count(),
            torch.cuda.current_device(),
            torch.cuda.get_device_name(torch.cuda.current_device()),
        )

    h5_path = resolve_output_h5(output)
    pdb_dir = resolve_output_pdb_dir(output) if write_pdb else None
    if pdb_dir is not None:
        pdb_dir.mkdir(parents=True, exist_ok=True)

    done = set()
    if h5_path.exists():
        with h5py.File(h5_path, "r") as h5:
            if "Entry" in h5:
                done = {
                    x.decode() if isinstance(x, bytes) else str(x)
                    for x in h5["Entry"][:]
                }
        logger.info("Resuming: %d already done", len(done))

    model_config_obj = model_config(config_preset)
    processor_config = model_config(config_preset)
    with processor_config.unlocked():
        processor_config.data.common.use_templates = False
        processor_config.model.template.enabled = False
        if max_msa_clusters is not None:
            processor_config.data.predict.max_msa_clusters = max_msa_clusters
        if max_extra_msa is not None:
            processor_config.data.predict.max_extra_msa = max_extra_msa
        if query_crop_size is not None:
            processor_config.data.predict.crop_size = query_crop_size
    processor = feature_pipeline.FeaturePipeline(processor_config.data)
    logger.info(
        "Feature pipeline settings: max_msa_clusters=%d max_extra_msa=%d crop_size=%s seed=%d",
        processor_config.data.predict.max_msa_clusters,
        processor_config.data.predict.max_extra_msa,
        processor_config.data.predict.crop_size,
        feature_seed,
    )

    if jax_param_path is None and openfold_checkpoint_path is None:
        jax_param_path = default_jax_params_path(config_preset)

    if jax_param_path is not None and not jax_param_path.exists():
        raise click.ClickException(f"Missing JAX params: {jax_param_path}")

    if openfold_checkpoint_path is not None and not openfold_checkpoint_path.exists():
        raise click.ClickException(
            f"Missing OpenFold checkpoint: {openfold_checkpoint_path}"
        )

    logger.info("Loading OpenFold model...")
    model = load_model(
        model_config_obj,
        config_preset,
        model_device,
        jax_param_path,
        openfold_checkpoint_path,
    )
    model.config.template.enabled = False
    logger.info("Model loaded on %s", next(model.parameters()).device)

    ids = []
    with open(id_list) as f:
        for i, line in enumerate(f):
            if i < start:
                continue
            if end is not None and i >= end:
                break
            ids.append(line.strip())

    logger.info("Processing %d clusters", len(ids))

    buffer = []
    processed = 0
    failed = 0
    missing = 0
    skipped_done = 0

    for cid in ids:
        already_embedded = cid in done
        pdb_path = pdb_dir / f"{cid}.pdb" if pdb_dir is not None else None
        if already_embedded:
            if not write_pdb:
                skipped_done += 1
                continue
            if pdb_path is not None and pdb_path.exists():
                skipped_done += 1
                continue

        msa_source = find_msa_text(tree_root, cid)
        if msa_source is None:
            logger.warning("Missing %s", cid)
            missing += 1
            continue
        msa_name, msa_text = msa_source

        try:
            msa_obj, msa_stats = load_msa_from_text(msa_name, msa_text)

            raw_num_seq = len(msa_obj.sequences)
            raw_num_res = len(msa_obj.sequences[0])
            feature_dict = msa_to_feature_dict(msa_obj)
            processed_feature_dict = process_feature_dict(
                feature_dict, processor, model_device
            )
            processed_msa_tokens = get_processed_msa_tokens(processed_feature_dict)
            logger.debug(
                "%s devices: first_feature=%s raw_msa=%s",
                cid,
                next(iter(processed_feature_dict.values())).device,
                processed_msa_tokens.device,
            )
            out, emb = run_model(model, processed_feature_dict, processed_msa_tokens)
            if write_pdb and pdb_path is not None:
                unrelaxed_protein = predict_structure_from_output(
                    processed_feature_dict,
                    out,
                )
                with open(pdb_path, "w") as fp:
                    fp.write(protein.to_pdb(unrelaxed_protein))

            if not already_embedded:
                buffer.append({"Entry": cid, "embedding": emb})
            processed += 1

            if len(buffer) >= 10:
                append_h5(h5_path, buffer)
                buffer.clear()

            logger.info(
                "Processed %s (format=%s query_len=%d msa_depth=%d sampled_depth=%d duplicates_removed=%d all_gap_rows_removed=%d length_mismatch_rows_removed=%d%s)",
                cid,
                msa_stats["source_format"],
                raw_num_res,
                raw_num_seq,
                int(processed_msa_tokens.shape[0]),
                msa_stats["duplicates_removed"],
                msa_stats["all_gap_rows_removed"],
                msa_stats["length_mismatch_rows_removed"],
                f" pdb={pdb_path.name}" if write_pdb and pdb_path is not None else "",
            )

        except torch.cuda.OutOfMemoryError:
            logger.error("OOM %s", cid)
            failed += 1
            torch.cuda.empty_cache()
        except Exception as e:
            logger.exception("Fail %s: %s", cid, e)
            failed += 1
            torch.cuda.empty_cache()

    if buffer:
        append_h5(h5_path, buffer)

    logger.info(
        "Summary: processed=%d failed=%d missing=%d skipped_done=%d",
        processed,
        failed,
        missing,
        skipped_done,
    )

    if processed == 0:
        raise click.ClickException(
            f"No embeddings were written for slice {start}:{end}. "
            f"failed={failed}, missing={missing}, skipped_done={skipped_done}"
        )

    logger.info("DONE")


if __name__ == "__main__":
    main()
