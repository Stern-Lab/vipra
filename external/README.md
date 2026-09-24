# External Resources

This directory contains external dependencies and local resources.

## OpenFold submodule

`external/openfold/` is intended to be a Git submodule pointing to the upstream
OpenFold repository. Fetch it with:

```bash
git submodule update --init --recursive external/openfold
```

The ViPRA wrapper imports OpenFold from this path by default.

## Local-only resources

The following resources are optional and should not be committed:

- `external/hhsearch_blasttab/`: HHsearch BLAST-tab intermediates, if
  recomputing the matched HHsearch transfer benchmark.
- `external/hhsearch_all_vs_all/`: all-vs-all HHsearch outputs used by optional
  diversity analyses.
- `external/databases/`: local sequence/profile databases for MMseqs2,
  HHsearch or OpenFold workflows.

The prediction wrapper does not require HHsearch or MMseqs2 databases. It does
require an importable OpenFold package unless `--openfold-h5` is supplied.
