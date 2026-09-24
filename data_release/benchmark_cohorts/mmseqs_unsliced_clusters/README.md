# Unsliced MMseqs cluster resources

These directories contain the deposited MMseqs cluster resources used by the
paper. Large MMseqs internal databases are not included; the deposited files are
the release-facing tables and representative FASTA files.

## Directories

- `id0.5/`: MMseqs resource generated at 50% sequence identity and 70% coverage.
- `id0.3/`: MMseqs resource generated at 30% sequence identity and 70% coverage.

Each directory contains:

- `clusters.tsv.gz`: cluster-to-member assignments.
- `cluster_summary.tsv.gz`: full cluster summary.
- `representatives.fasta.gz`: all representative sequences.
- `vertebrate_cluster_summary.tsv.gz`: vertebrate-virus cluster subset.
- `vertebrate_cluster_summary_go_terms_similarity_split_cv.tsv.gz`: GO-annotated
  similarity-split cross-validation table.
- `vertebrate_cluster_summary_go_terms_family_split_cv.tsv.gz`: GO-annotated
  family-split cross-validation table.
- `vertebrate_cluster_summary_family_split_coronaviridae_heldout.tsv.gz`:
  family-split held-out case-study table.
- `vertebrate_representatives.fasta`: representative FASTA for the vertebrate
  subset.
- `split.txt`: split metadata copied with the source resource.

The 50% resource also includes:

- `vertebrate_cluster_summary_no_tilv.tsv.gz`
- `tilv_representatives.fasta`
