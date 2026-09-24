# Data and Model Availability

This repository is structured so it can be mirrored directly to a public Git
repository and archived on Zenodo.

## Included in this repository

- Manuscript upload files in `manuscript/`.
- Processed benchmark, case-study, figure-source and lineage-control tables in
  `data_release/`.
- The deposited ViPRA model and inference scripts in `software_release/`.
- Checksums in `SHA256SUMS.txt`.

## Large files

Large binary artifacts are intentionally tracked through Git LFS, as configured
in `.gitattributes`. Before public release, verify that GitHub and Zenodo both
received the full LFS objects, not pointer files only.

## Zenodo placeholders

Replace the DOI placeholders in `README.md`, `CITATION.cff` and `.zenodo.json`
after creating the final Zenodo record.

## External resources

The repository does not include large third-party databases used by HHsearch,
MMseqs2 or OpenFold. Reproducibility scripts that require such resources expect
them under `external/` or through explicit command-line arguments.
