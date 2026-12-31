#!/usr/bin/env python3
"""Create mean-pooled ProtT5 protein embeddings in classifier-compatible HDF5.

The normal mode embeds the zero-based FASTA slice given by ``--start`` and
``--end``, so the input can be split across as many parallel runs as the
available hardware allows.  ``--merge`` combines the resulting HDF5 shards
without loading all vectors into memory.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch

try:
    import h5py
except ImportError:  # Allow --help and preprocessing checks outside the GPU environment.
    h5py = None


DEFAULT_MODEL = "Rostlab/prot_t5_xl_half_uniref50-enc"
RARE_RESIDUES = re.compile(r"[UZOB]")
VALID_RESIDUES = re.compile(r"^[ACDEFGHIKLMNPQRSTVWXY]+$")


def _read_fasta(path: Path, start: int, end: int | None) -> list[tuple[str, str]]:
    """Materialize a slice and reject duplicate identifiers.

    This separate wrapper keeps batching deterministic after sorting by length.
    """
    # The explicit implementation avoids subtle index changes at FASTA EOF.
    records: list[tuple[str, str]] = []
    entry: str | None = None
    chunks: list[str] = []
    record_index = -1

    def add_record() -> bool:
        nonlocal records
        if entry is None:
            return False
        if record_index < start:
            return False
        if end is not None and record_index >= end:
            return True
        raw = "".join(chunks).replace(" ", "").upper()
        if not raw:
            raise ValueError(f"Empty sequence for FASTA entry {entry!r}")
        normalized = RARE_RESIDUES.sub("X", raw)
        if not VALID_RESIDUES.fullmatch(normalized):
            bad = sorted(set(re.sub(r"[ACDEFGHIKLMNPQRSTVWXY]", "", normalized)))
            raise ValueError(f"Unsupported residue(s) {bad} in FASTA entry {entry!r}")
        records.append((entry, normalized))
        return False

    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if add_record():
                    break
                record_index += 1
                entry = line[1:].split()[0]
                if not entry:
                    raise ValueError("FASTA header has no identifier")
                chunks = []
            else:
                if entry is None:
                    raise ValueError("Sequence encountered before the first FASTA header")
                chunks.append(line)
        else:
            add_record()

    entries = [item[0] for item in records]
    if len(entries) != len(set(entries)):
        raise ValueError("Duplicate FASTA identifiers occur within this slice")
    return records


def batches_by_padded_token_budget(
    records: Sequence[tuple[str, str]], max_tokens: int
) -> Iterator[list[tuple[str, str]]]:
    """Batch length-sorted records using padded batch size x sequence length."""
    batch: list[tuple[str, str]] = []
    max_length = 0
    for record in sorted(records, key=lambda item: len(item[1])):
        candidate_max = max(max_length, len(record[1]) + 1)  # tokenizer adds EOS
        if batch and (len(batch) + 1) * candidate_max > max_tokens:
            yield batch
            batch = []
            max_length = 0
        batch.append(record)
        max_length = max(max_length, len(record[1]) + 1)
    if batch:
        yield batch


class H5Writer:
    def __init__(self, path: Path, model_name: str, store_dtype: str, resume: bool):
        if h5py is None:
            raise ImportError("ProtT5 HDF5 output requires h5py")
        self.path = path
        self.np_dtype = np.float16 if store_dtype == "float16" else np.float32
        if path.exists() and not resume:
            raise FileExistsError(f"{path} already exists; use --resume or choose another output")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.h5 = h5py.File(path, "a")
        if "Entry" in self.h5:
            required = {"Entry", "embedding", "SequenceLength"}
            if not required.issubset(self.h5):
                raise ValueError(f"Incomplete existing HDF5: {path}")
            sizes = {self.h5[name].shape[0] for name in required}
            if len(sizes) != 1:
                raise ValueError(f"Inconsistent dataset row counts in {path}")
            existing_model = str(self.h5.attrs.get("model_name", ""))
            if existing_model and existing_model != model_name:
                raise ValueError(f"Existing file uses model {existing_model}, not {model_name}")
            existing_dtype = str(self.h5.attrs.get("embedding_dtype", ""))
            if existing_dtype and existing_dtype != store_dtype:
                raise ValueError(
                    f"Existing file stores {existing_dtype}, not requested {store_dtype}"
                )
        self.h5.attrs["model_name"] = model_name
        self.h5.attrs["pooling"] = "mean_residue_excluding_special_and_padding_tokens"
        self.h5.attrs["rare_residue_normalization"] = "U,Z,O,B -> X"
        self.h5.attrs["embedding_dtype"] = store_dtype

    @property
    def done(self) -> set[str]:
        if "Entry" not in self.h5:
            return set()
        return {
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in self.h5["Entry"][:]
        }

    def append(self, entries: Sequence[str], lengths: Sequence[int], embeddings: np.ndarray) -> None:
        if not entries:
            return
        embeddings = np.asarray(embeddings, dtype=self.np_dtype)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(entries):
            raise ValueError(f"Invalid embedding batch shape {embeddings.shape}")
        if not np.isfinite(embeddings).all() or not np.any(embeddings != 0, axis=1).all():
            raise ValueError("ProtT5 returned a non-finite or all-zero embedding")

        old = self.h5["Entry"].shape[0] if "Entry" in self.h5 else 0
        dim = embeddings.shape[1]
        if "Entry" not in self.h5:
            self.h5.create_dataset(
                "Entry", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype("utf-8")
            )
            self.h5.create_dataset(
                "SequenceLength", shape=(0,), maxshape=(None,), dtype=np.int32
            )
            self.h5.create_dataset(
                "embedding",
                shape=(0, dim),
                maxshape=(None, dim),
                dtype=self.np_dtype,
                chunks=(min(1024, max(1, len(entries))), dim),
            )
        elif self.h5["embedding"].shape[1] != dim:
            raise ValueError(
                f"Embedding dimension changed from {self.h5['embedding'].shape[1]} to {dim}"
            )

        new = old + len(entries)
        for name in ("Entry", "SequenceLength", "embedding"):
            shape = (new,) if name != "embedding" else (new, dim)
            self.h5[name].resize(shape)
        self.h5["Entry"][old:new] = list(entries)
        self.h5["SequenceLength"][old:new] = np.asarray(lengths, dtype=np.int32)
        self.h5["embedding"][old:new] = embeddings
        self.h5.flush()

    def close(self) -> None:
        self.h5.close()


@torch.inference_mode()
def embed_batch(model, tokenizer, records: Sequence[tuple[str, str]], device: torch.device) -> np.ndarray:
    sequences = [" ".join(sequence) for _, sequence in records]
    encoded = tokenizer(
        sequences,
        add_special_tokens=True,
        padding=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)

    pooled = []
    for row, (_, sequence) in enumerate(records):
        # ProtT5 produces one token per spaced residue followed by EOS.
        observed_tokens = int(attention_mask[row].sum().item())
        if observed_tokens != len(sequence) + 1:
            raise ValueError(
                f"Tokenizer produced {observed_tokens} non-padding tokens for "
                f"{len(sequence)} residues"
            )
        pooled.append(outputs.last_hidden_state[row, : len(sequence)].float().mean(dim=0))
    return torch.stack(pooled).cpu().numpy()


def run_embeddings(args: argparse.Namespace) -> None:
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        raise ValueError("Require 0 <= --start < --end")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA was requested but is not available")

    records = _read_fasta(args.input, args.start, args.end)
    writer = H5Writer(args.output, args.model, args.store_dtype, args.resume)
    try:
        done = writer.done
        records = [(entry, seq) for entry, seq in records if entry not in done]
        logging.info("Embedding %d sequences (%d already present)", len(records), len(done))
        if not records:
            return

        from transformers import T5EncoderModel, T5Tokenizer

        device = torch.device(args.device)
        model_dtype = torch.float16 if device.type == "cuda" else torch.float32
        tokenizer = T5Tokenizer.from_pretrained(args.model, do_lower_case=False)
        model = T5EncoderModel.from_pretrained(args.model, torch_dtype=model_dtype)
        model = model.eval().to(device)

        total = 0
        for batch in batches_by_padded_token_budget(records, args.max_tokens):
            entries = [entry for entry, _ in batch]
            lengths = [len(sequence) for _, sequence in batch]
            embeddings = embed_batch(model, tokenizer, batch, device)
            writer.append(entries, lengths, embeddings)
            total += len(batch)
            logging.info("Wrote %d/%d sequences", total, len(records))
    finally:
        writer.close()


def list_entries(path: Path) -> None:
    """Print validated entry IDs from a completed or partially completed file."""
    if h5py is None:
        raise ImportError("Listing ProtT5 HDF5 entries requires h5py")
    with h5py.File(path, "r") as src:
        required = {"Entry", "embedding", "SequenceLength"}
        if not required.issubset(src):
            raise ValueError(f"HDF5 is incomplete: {path}")
        row_count = src["Entry"].shape[0]
        if src["embedding"].ndim != 2 or src["embedding"].shape[0] != row_count:
            raise ValueError(f"Entry/embedding row mismatch in {path}")
        if src["SequenceLength"].shape != (row_count,):
            raise ValueError(f"Entry/SequenceLength row mismatch in {path}")

        entries = [
            value.decode("utf-8") if isinstance(value, bytes) else str(value)
            for value in src["Entry"][:]
        ]
        if any(not entry for entry in entries) or len(entries) != len(set(entries)):
            raise ValueError(f"Empty or duplicate Entry values in {path}")

        for start in range(0, row_count, 4096):
            batch = src["embedding"][start : start + 4096]
            valid = np.isfinite(batch).all(axis=1) & np.any(batch != 0, axis=1)
            if not valid.all():
                bad = np.where(~valid)[0] + start
                raise ValueError(f"Invalid embedding rows in {path}: {bad[:10].tolist()}")

    for entry in entries:
        print(entry)


def merge_shards(shard_dir: Path, output: Path, base: Path | None = None) -> None:
    if h5py is None:
        raise ImportError("Merging ProtT5 HDF5 shards requires h5py")
    shards = sorted(
        shard_dir.glob("prott5_chunk_*.h5"),
        key=lambda path: int(path.stem.rsplit("_", 1)[1]),
    )
    if not shards:
        raise FileNotFoundError(f"No prott5_chunk_*.h5 files found in {shard_dir}")
    replacing_base = base is not None and output.resolve() == base.resolve()
    if output.exists() and not replacing_base:
        raise FileExistsError(f"Refusing to overwrite existing merged file: {output}")
    if base is not None and not base.exists():
        raise FileNotFoundError(f"Base HDF5 does not exist: {base}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + f".{os.getpid()}.incomplete")

    sources = ([base] if base is not None else []) + shards

    seen: set[str] = set()
    out_h5: h5py.File | None = None
    reference_attrs: dict[str, str] | None = None
    try:
        for source in sources:
            assert source is not None
            with h5py.File(source, "r") as src:
                required = {"Entry", "embedding", "SequenceLength"}
                if not required.issubset(src):
                    raise ValueError(f"Embedding file is incomplete: {source}")
                entries = [
                    value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in src["Entry"][:]
                ]
                duplicates = seen.intersection(entries)
                if duplicates or len(entries) != len(set(entries)):
                    raise ValueError(
                        f"Duplicate entries while merging {source}: {sorted(duplicates)[:5]}"
                    )
                seen.update(entries)

                shard_attrs = {
                    key: str(src.attrs.get(key, ""))
                    for key in ("model_name", "pooling", "rare_residue_normalization", "embedding_dtype")
                }
                if reference_attrs is None:
                    reference_attrs = shard_attrs
                elif shard_attrs != reference_attrs:
                    raise ValueError(f"Model or pooling metadata differs in {source}")

                if out_h5 is None:
                    out_h5 = h5py.File(temporary, "w")
                    for key, value in src.attrs.items():
                        out_h5.attrs[key] = value
                    dim = src["embedding"].shape[1]
                    out_h5.create_dataset(
                        "Entry", shape=(0,), maxshape=(None,), dtype=h5py.string_dtype("utf-8")
                    )
                    out_h5.create_dataset(
                        "SequenceLength", shape=(0,), maxshape=(None,), dtype=np.int32
                    )
                    out_h5.create_dataset(
                        "embedding", shape=(0, dim), maxshape=(None, dim),
                        dtype=src["embedding"].dtype, chunks=(min(1024, max(1, len(entries))), dim)
                    )

                old = out_h5["Entry"].shape[0]
                new = old + len(entries)
                dim = out_h5["embedding"].shape[1]
                if src["embedding"].shape != (len(entries), dim):
                    raise ValueError(
                        f"Unexpected embedding shape in {source}: {src['embedding'].shape}"
                    )
                out_h5["Entry"].resize((new,))
                out_h5["SequenceLength"].resize((new,))
                out_h5["embedding"].resize((new, dim))
                out_h5["Entry"][old:new] = entries
                out_h5["SequenceLength"][old:new] = src["SequenceLength"][:]
                out_h5["embedding"][old:new] = src["embedding"][:]
                logging.info("Merged %s (%d rows)", source.name, len(entries))

        assert out_h5 is not None
        out_h5.attrs["appended_shards"] = len(shards)
        out_h5.attrs["row_count"] = len(seen)
        out_h5.close()
        out_h5 = None
        temporary.replace(output)
        logging.info("Wrote %d embeddings to %s", len(seen), output)
    except Exception:
        if out_h5 is not None:
            out_h5.close()
        temporary.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Input FASTA")
    parser.add_argument("--output", type=Path, help="Output HDF5")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-tokens", type=int, default=4000,
        help="Maximum padded tokens (batch size x longest sequence); reduce after CUDA OOM",
    )
    parser.add_argument("--store-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge", type=Path, metavar="SHARD_DIR")
    parser.add_argument("--base", type=Path, help="Existing HDF5 to prepend during merge")
    parser.add_argument("--list-entries", type=Path, metavar="HDF5")
    args = parser.parse_args()
    modes = sum(value is not None for value in (args.input, args.merge, args.list_entries))
    if modes != 1:
        parser.error("choose exactly one of --input, --merge, or --list-entries")
    if args.list_entries is None and args.output is None:
        parser.error("--output is required for embedding and merge modes")
    if args.base is not None and args.merge is None:
        parser.error("--base is only valid with --merge")
    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    if args.list_entries is not None:
        list_entries(args.list_entries)
    elif args.merge is not None:
        merge_shards(args.merge, args.output, args.base)
    else:
        run_embeddings(args)


if __name__ == "__main__":
    main()
