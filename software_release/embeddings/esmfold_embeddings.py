#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path
import logging
from logging.handlers import RotatingFileHandler
from typing import Iterable, List, Tuple, Optional, Dict, Any

import click
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from esm import pretrained

# Speed knobs
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass


# ================================================================
# Logging
# ================================================================
def setup_logger(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("esmfold")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fh = RotatingFileHandler(log_path, maxBytes=20_000_000, backupCount=3)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


# ================================================================
# FASTA reader
# ================================================================
def read_fasta(path: str, start: int, end: Optional[int], logger):
    seq_id = None
    seq = []
    idx = -1

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if seq_id is not None:
                    idx += 1
                    if idx >= start and (end is None or idx < end):
                        full = "".join(seq)
                        yield seq_id, full
                    if end is not None and idx >= end:
                        return
                seq_id = line[1:].split()[0]
                seq = []
            else:
                seq.append(line)

        # flush last
        if seq_id is not None:
            idx += 1
            if idx >= start and (end is None or idx < end):
                full = "".join(seq)
                yield seq_id, full


# ================================================================
# Grouping by length (kept)
# ================================================================
def group_by_length(records: List[Tuple[str, str]], target_tokens: int = 4000):
    df = sorted(records, key=lambda x: len(x[1]))
    groups: List[List[Tuple[str, str]]] = []
    current: List[Tuple[str, str]] = []
    max_len = 0

    for entry, seq in df:
        current.append((entry, seq))
        max_len = max(max_len, len(seq))
        if len(current) * max_len > target_tokens:
            groups.append(current)
            current = []
            max_len = 0

    if current:
        groups.append(current)
    return groups


# ================================================================
# Token-budget batching (FAST)
# ================================================================
def batches_by_token_budget(
    seqs: List[str],
    max_tokens: int,
) -> Iterable[List[str]]:
    """
    Yield batches where sum(len(seq)+2) <= max_tokens.
    Keeps order. Best if seqs are already sorted by length.
    """
    batch: List[str] = []
    used = 0
    for s in seqs:
        tok = len(s) + 2  # BOS/EOS
        if batch and used + tok > max_tokens:
            yield batch
            batch = []
            used = 0
        batch.append(s)
        used += tok
    if batch:
        yield batch


# ================================================================
# FAST ESM2 embedding extraction
# ================================================================
@torch.no_grad()
def compute_esm2_token_batched(
    model,
    seqs: List[str],
    *,
    max_tokens: int = 12000,
    pad_to_multiple_of: int = 8,
    autocast_fp16: bool = True,
    store_fp16: bool = True,
) -> np.ndarray:
    """
    Compute pooled ESM2 embeddings for sequences using token-budget batching.

    Returns: (N, 2560) numpy array (float16 if store_fp16 else float32)

    Notes:
    - Uses mean over token dimension, including special tokens 
    """
    batch_converter = model.esm.alphabet.get_batch_converter()
    device = next(model.esm.parameters()).device
    repr_layer = model.esm.num_layers

    out_chunks: List[torch.Tensor] = []

    for batch in batches_by_token_budget(seqs, max_tokens=max_tokens):
        data = [(f"seq{i}", s) for i, s in enumerate(batch)]
        _, _, toks = batch_converter(data)  # toks: [B, T] long
        toks = toks.to(device)

        # pad sequence length to multiple-of-8 for faster kernels
        if pad_to_multiple_of and pad_to_multiple_of > 1:
            pad = (-toks.shape[1]) % pad_to_multiple_of
            if pad:
                # ESM alphabet pad index is typically 1, but safest to use alphabet.padding_idx
                pad_idx = model.esm.alphabet.padding_idx
                toks = F.pad(toks, (0, pad), value=pad_idx)

        if autocast_fp16:
            with torch.cuda.amp.autocast(dtype=torch.float16):
                out = model.esm(
                    toks,
                    repr_layers=[repr_layer],
                    return_contacts=False,
                    need_head_weights=False,
                )
                reps = out["representations"][repr_layer]  # [B, T, C]
                emb = reps.mean(dim=1)  # [B, C]
        else:
            out = model.esm(
                toks,
                repr_layers=[repr_layer],
                return_contacts=False,
                need_head_weights=False,
            )
            reps = out["representations"][repr_layer]
            emb = reps.mean(dim=1)

        if store_fp16:
            emb = emb.half()
        else:
            emb = emb.float()

        # keep on GPU for now; we will cat then do 1 CPU transfer per call
        out_chunks.append(emb)

    embs = torch.cat(out_chunks, dim=0) if out_chunks else torch.empty((0, 2560), device=device)
    embs_np = embs.cpu().numpy()
    return embs_np


# ================================================================
# Folding + extraction (same as your original, minor GPU-sync tweaks)
# ================================================================
def fold_sequence(model, seq: str, entry: str, outdir: Path, write_pdb: bool, logger):
    try:
        with torch.no_grad():
            out = model.infer(seq)

        # pLDDT per residue
        plddt_atom = out["plddt"][0].detach().float()
        atom_exists = out["atom37_atom_exists"][0].detach().bool()

        valid_counts = atom_exists.sum(dim=1).clamp(min=1).float()
        plddt_residue = (plddt_atom * atom_exists.float()).sum(dim=1) / valid_counts
        plddt_mean = float(plddt_residue.mean().item())

        # structural embedding s_s (L x 1024)
        s_s = out["s_s"][0].detach().float()

        mean_s_s = s_s.mean(dim=0)
        denom = plddt_residue.sum()
        weighted_s_s = torch.where(
            denom > 0,
            (s_s * plddt_residue[:, None]).sum(dim=0) / denom,
            mean_s_s,
        )

        # pTM
        ptm = float(out.get("ptm", torch.tensor(0.0, device=s_s.device)).detach().float().item())

        # Optional PDB
        if write_pdb and plddt_mean >= 70:
            try:
                pdb_str = model.infer_pdb(seq)
                pdb_dir = outdir / "pdbs"
                pdb_dir.mkdir(parents=True, exist_ok=True)
                with open(pdb_dir / f"{entry}.pdb", "w") as f:
                    f.write(pdb_str)
            except Exception as e:
                logger.error(f"Failed to write PDB for {entry}: {e}")

        # Move to CPU (one shot)
        plddt_residue_np = plddt_residue.cpu().numpy().astype(np.float32)
        mean_s_s_np = mean_s_s.cpu().numpy().astype(np.float32)
        weighted_s_s_np = weighted_s_s.cpu().numpy().astype(np.float32)

        return {
            "Entry": entry,
            "length": len(seq),
            "plddt_residue": plddt_residue_np,
            "plddt_mean": plddt_mean,
            "mean_s_s": mean_s_s_np,
            "weighted_s_s": weighted_s_s_np,
            "ptm": ptm,
        }

    except Exception as e:
        logger.error(f"❌ fold_sequence crashed for {entry}: {e}")
        return {
            "Entry": entry,
            "length": len(seq),
            "plddt_residue": np.zeros((0,), dtype=np.float32),
            "plddt_mean": 0.0,
            "mean_s_s": np.zeros((1024,), dtype=np.float32),
            "weighted_s_s": np.zeros((1024,), dtype=np.float32),
            "ptm": 0.0,
        }


# ================================================================
# HDF5 writer (your original simple append, but store esm2 in f16 option)
# ================================================================
def append_hdf5(out_path: Path, rows: list, logger, *, esm2_dtype=np.float16):
    if not rows:
        return

    entries = np.array([r["Entry"] for r in rows], dtype=object)
    lengths = np.array([r["length"] for r in rows], dtype=np.int32)
    plddt_mean = np.array([r["plddt_mean"] for r in rows], dtype=np.float32)
    ptm = np.array([r["ptm"] for r in rows], dtype=np.float32)

    vlen_float = h5py.vlen_dtype(np.float32)

    plddt_list = [r["plddt_residue"] for r in rows]

    mean_s_s = np.vstack([r["mean_s_s"] for r in rows]).astype(np.float32)
    weighted_s_s = np.vstack([r["weighted_s_s"] for r in rows]).astype(np.float32)

    esm2 = np.vstack([r["esm2"] for r in rows]).astype(esm2_dtype)

    mode = "a" if out_path.exists() else "w"

    with h5py.File(out_path, mode) as h5:

        def ensure(name, shape, maxshape, dtype):
            if name not in h5:
                return h5.create_dataset(
                    name,
                    shape=shape,
                    maxshape=maxshape,
                    dtype=dtype,
                    compression="gzip",
                    compression_opts=1,  # faster
                    chunks=True,
                )
            return h5[name]

        old = h5["Entry"].shape[0] if "Entry" in h5 else 0
        new = old + len(rows)

        ds_entry = ensure("Entry", (old,), (None,), h5py.string_dtype())
        ds_entry.resize((new,))
        ds_entry[old:new] = entries

        ds_len = ensure("length", (old,), (None,), np.int32)
        ds_len.resize((new,))
        ds_len[old:new] = lengths

        ds_mean = ensure("plddt_mean", (old,), (None,), np.float32)
        ds_mean.resize((new,))
        ds_mean[old:new] = plddt_mean

        ds_ptm = ensure("ptm", (old,), (None,), np.float32)
        ds_ptm.resize((new,))
        ds_ptm[old:new] = ptm

        ds_plddt = ensure("plddt", (old,), (None,), vlen_float)
        ds_plddt.resize((new,))
        ds_plddt[old:new] = plddt_list

        ds_mean_s_s = ensure("mean_s_s", (old, 1024), (None, 1024), np.float32)
        ds_mean_s_s.resize((new, 1024))
        ds_mean_s_s[old:new] = mean_s_s

        ds_weighted = ensure("weighted_s_s", (old, 1024), (None, 1024), np.float32)
        ds_weighted.resize((new, 1024))
        ds_weighted[old:new] = weighted_s_s

        ds_esm2 = ensure("esm2", (old, 2560), (None, 2560), esm2_dtype)
        ds_esm2.resize((new, 2560))
        ds_esm2[old:new] = esm2

    logger.info(f"💾 Appended {len(rows)} rows → {out_path}")


# ================================================================
# CLI
# ================================================================
@click.command()
@click.option("--input", "input_path", required=True, help="Input FASTA file")
@click.option("--output", required=True, help="Output directory")
@click.option("--start", default=0, type=int, help="Start index (0-based, inclusive)")
@click.option("--end", default=None, type=int, help="End index (0-based, exclusive)")
@click.option("--fold", is_flag=True, default=False, help="Fold sequences with ESMFold")
@click.option("--save-interval", default=2000, type=int, help="Flush to HDF5 every N entries")
@click.option("--write-pdb/--no-write-pdb", default=True, help="Write PDB if mean pLDDT >= 70")
@click.option("--resume", is_flag=True, default=False)
@click.option("--esm2-max-tokens", default=12000, type=int, help="Token budget per ESM2 batch")
@click.option("--pad-multiple", default=8, type=int, help="Pad token length to multiple (0 disables)")
@click.option("--no-autocast", is_flag=True, default=False, help="Disable AMP autocast for ESM2")
@click.option("--store-emb-fp32", is_flag=True, default=False, help="Store ESM2 embeddings as float32 (slower IO)")
def main(
    input_path: str,
    output: str,
    start: int,
    end: Optional[int],
    fold: bool,
    save_interval: int,
    write_pdb: bool,
    resume: bool,
    esm2_max_tokens: int,
    pad_multiple: int,
    no_autocast: bool,
    store_emb_fp32: bool,
):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but not available.")

    outdir = Path(output)
    outdir.mkdir(parents=True, exist_ok=True)

    h5_path = outdir / "esmfold_output.h5"
    done_entries = set()

    if h5_path.exists():
        if resume:
            print(f"🔁 Resuming from existing HDF5: {h5_path}")
            with h5py.File(h5_path, "r") as h5:
                if "Entry" in h5:
                    raw = h5["Entry"][:]
                    done_entries = set(
                        e.decode("utf-8") if isinstance(e, (bytes, bytearray)) else str(e)
                        for e in raw
                    )
                    print(f"   → Found {len(done_entries)} completed entries.")
                else:
                    print("   → HDF5 exists but empty. Starting fresh.")
        else:
            print("Exiting to not overwrite (use --resume to append).")
            raise SystemExit(1)
    else:
        print(f"🆕 Starting fresh: {h5_path}")

    logger = setup_logger(outdir / "esmfold.log")

    logger.info("📥 Reading FASTA...")
    records_all = list(read_fasta(input_path, start, end, logger))
    logger.info(f"Loaded {len(records_all)} sequences from FASTA slice")

    if resume and done_entries:
        records = [(e, s) for (e, s) in records_all if e not in done_entries]
        logger.info(f"⏭️ Skipping {len(records_all) - len(records)} entries at FASTA stage (resume)")
    else:
        records = records_all

    logger.info(f"Remaining sequences to process: {len(records)}")

    groups = group_by_length(records)
    logger.info(f"🔀 {len(groups)} length groups created")

    logger.info("🧠 Loading ESMFold…")
    model = pretrained.esmfold_v1().eval().cuda()

    # Make ESM2 fast
    model.esm = model.esm.half()
    logger.info("✅ ESMFold ready (ESM2 in FP16)")

    buffer: List[Dict[str, Any]] = []
    total_written = 0
    total_skipped = 0

    esm2_store_dtype = np.float32 if store_emb_fp32 else np.float16

    for group_id, group in enumerate(groups):
        entries = [e for e, _ in group]
        seqs = [s for _, s in group]

        # IMPORTANT: for token-budget batching, sorting helps efficiency
        order = np.argsort([len(s) for s in seqs])
        seqs_sorted = [seqs[i] for i in order]

        logger.info(
            f"🧬 Group {group_id+1}/{len(groups)} "
            f"(size={len(group)}, max_len={max(len(s) for s in seqs)}) "
            f"→ esm2_max_tokens={esm2_max_tokens}, pad_multiple={pad_multiple}"
        )

        embs_sorted = compute_esm2_token_batched(
            model,
            seqs_sorted,
            max_tokens=esm2_max_tokens,
            pad_to_multiple_of=(pad_multiple if pad_multiple > 0 else 1),
            autocast_fp16=(not no_autocast),
            store_fp16=(not store_emb_fp32),
        )

        # Put embeddings back to original group order
        embs = np.empty_like(embs_sorted)
        for out_i, orig_i in enumerate(order):
            embs[orig_i] = embs_sorted[out_i]

        # Process each sequence
        for entry, seq, emb in zip(entries, seqs, embs):
            if entry in done_entries:
                total_skipped += 1
                continue

            if fold:
                res = fold_sequence(model, seq, entry, outdir, write_pdb, logger)

                buffer.append(
                    {
                        "Entry": res["Entry"],
                        "length": res["length"],
                        "plddt_residue": res["plddt_residue"],
                        "plddt_mean": res["plddt_mean"],
                        "mean_s_s": res["mean_s_s"],
                        "weighted_s_s": res["weighted_s_s"],
                        "ptm": res["ptm"],
                        "esm2": emb,  # f16 or f32 depending on flag
                    }
                )
            else:
                buffer.append(
                    {
                        "Entry": entry,
                        "length": len(seq),
                        "plddt_residue": np.zeros((0,), dtype=np.float32),
                        "plddt_mean": -1.0,
                        "mean_s_s": np.zeros((1024,), dtype=np.float32),
                        "weighted_s_s": np.zeros((1024,), dtype=np.float32),
                        "ptm": -1.0,
                        "esm2": emb,  # f16 or f32 depending on flag
                    }
                )

            if len(buffer) >= save_interval:
                append_hdf5(h5_path, buffer, logger, esm2_dtype=esm2_store_dtype)
                total_written += len(buffer)
                buffer.clear()

    if buffer:
        append_hdf5(h5_path, buffer, logger, esm2_dtype=esm2_store_dtype)
        total_written += len(buffer)
        buffer.clear()

    logger.info("🎉 DONE")
    logger.info(f"📝 Total newly written entries: {total_written}")
    logger.info(f"↪️  Previously completed entries skipped: {total_skipped}")
    logger.info(f"📦 HDF5 stored at: {h5_path}")


if __name__ == "__main__":
    main()
