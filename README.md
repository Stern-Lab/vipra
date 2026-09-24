# ViPRA Paper Companion Repository

This repository contains the manuscript artifacts, processed data tables,
benchmark outputs and model-release files supporting the ViPRA preprint and
manuscript.

ViPRA is a protein-function prediction workflow for vertebrate-virus proteins.
The deposited inference wrapper takes a FASTA file, generates the required ESM2
and OpenFold-derived feature blocks, and applies the released all-label ViPRA
model.

## Repository Layout

- `manuscript/`: manuscript PDFs, DOCX files, LaTeX source, bibliography and
  graphical abstract files.
- `data_release/`: processed benchmark cohorts, homology benchmark outputs,
  figure source data, lineage-control outputs and case-study prediction tables.
- `software_release/`: ViPRA model, inference wrapper, OpenFold embedding helper,
  environment files and reproducibility scripts.
- `examples/`: tiny FASTA input for smoke testing command-line wiring.
- `external/`: OpenFold submodule plus local-only resources that should not be
  committed, such as large third-party databases.
- `FILES.txt` and `SHA256SUMS.txt`: release inventory and checksums.

## Quickstart

Create the ViPRA prediction environment:

```bash
conda env create -f software_release/environment_vipra.yml
conda activate vipra-predict
```

Create the OpenFold embedding environment:

```bash
conda env create -f software_release/environment_openfold_vipra.yml
```

Fetch the OpenFold submodule:

```bash
git submodule update --init --recursive external/openfold
export VIPRA_OPENFOLD_PYTHON=/path/to/vipra-openfold/bin/python
```

The wrapper uses `external/openfold/` by default. Advanced users can instead set
`VIPRA_OPENFOLD_PACKAGE_DIR` or pass `--openfold-package-dir`.

Run ViPRA on a FASTA file:

```bash
python software_release/vipra_predict.py \
  --fasta examples/example.fasta \
  --output-dir outputs/example
```

For larger jobs, use a CUDA-capable GPU. See `HARDWARE.md` for GPU, CUDA and
CPU notes.

## Model Release

`software_release/final_vipra_model/` contains:

- `model.joblib`: trained scikit-learn model.
- `label_binarizer.joblib`: label mapping object.
- `thresholds.csv`: term-specific output thresholds.
- `per_label_metrics_full.csv`: full-training diagnostics.
- `config.json`: sanitized training configuration.

The deposited model expects concatenated ESM2 and OpenFold-derived embeddings.
The wrapper generates both by default. Users with precomputed embeddings can pass
`--esm2-npz` and/or `--openfold-h5`.

## Data Release

`data_release/benchmark_cohorts/` contains:

- `matched_cluster_summary.tsv.gz`: the 8,487-cluster matched evaluation table,
  including cluster IDs, labels and `cv_fold`.
- `matched_cluster_ids.csv`: cluster IDs used in the matched homology/bootstrap
  comparison.
- `go_terms_above_0.5_percent_in_both.tsv`: retained 89-term GO vocabulary and
  support metadata.
- `id0.3_raw_train_test_audit.tsv.gz` and
  `id0.5_raw_train_test_audit.tsv.gz`: fold leakage audit outputs for the 30%
  and 50% identity resources.
- `mmseqs_unsliced_clusters/`: 30% and 50% identity MMseqs cluster resources,
  including cluster-to-member assignments, vertebrate-virus summaries, CV split
  tables and representative FASTA files.

Other `data_release/` subdirectories contain homology benchmark summaries,
learned-model prediction matrices, figure source data, lineage controls and
case-study outputs.

## Reproducibility Scripts

Scripts in `software_release/reproducibility_scripts/` use repository-relative
paths where possible. Some optional analyses require third-party tools or large
external intermediates, such as HHsearch BLAST-tab files. Place those resources
under `external/` or pass explicit command-line paths.

## Public Release Checklist

Before making the repository public:

- Replace DOI placeholders in `CITATION.cff`, `.zenodo.json` and manuscript data
  availability text.
- Replace `REPLACE_WITH_OWNER/REPLACE_WITH_REPO` in `CITATION.cff`.
- Finalize `LICENSE.md`.
- Confirm Git LFS has uploaded all large files listed in `.gitattributes`.
- Run `sha256sum -c SHA256SUMS.txt` after the final copy/upload.

## Citation

Citation details will be updated after journal and Zenodo identifiers are
available. See `CITATION.cff`.
