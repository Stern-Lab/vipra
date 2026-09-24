# MMseqs2 coverage-threshold sensitivity

This directory contains the reproducible analysis behind thesis Appendix section `sec:mmseqs_coverage_sensitivity`.

Run `run_searches.sh` to repeat the sensitive representative searches and table/figure generation. The script uses MMseqs2 18.8cc5c and the `phylo-trees` Python environment. The two searches each took about one minute and used approximately 1 GB estimated memory. They search 8,596 and 9,263 benchmark representatives; analysis is restricted to the 8,465 and 9,183 clusters retained in the final member-aware benchmark.

Key files:

- `analyze_coverage.py`: reciprocal deduplication, coverage bins, graph components, fold connectivity, member-level 50% summary and figure generation.
- `raw/`: MMseqs2 `convertalis` output with identifiers, identity, lengths, coverage, E-value, bit score and coordinates.
- `tables/pair_summary.tsv`: below-70% headline results.
- `tables/coverage_bins.tsv`: requested coverage intervals.
- `tables/representative_component_sensitivity.tsv`: 70/50/30% component and fold sensitivity.
- `tables/member_level_50pct_summary.tsv`: reused all-member benchmark clustering.
- `tables/manual_inspection.tsv` and `manual_inspection_breakdown.tsv`: curated biological inspection.
- `figures/coverage_and_component_sensitivity.pdf`: thesis-ready supplementary figure.
- `REPORT.md`: interpretation, scope and limitations.

The sensitive 70/50/30% graph analysis is representative-level. The 50% control is member-level and contains 4.57 million (30%-identity resource) or 4.54 million (50%-identity resource) benchmark member sequences. A timed all-member Linclust trial produced about 1 GB of temporary data but did not finish its network-filesystem merge cleanly, so additional member-level 70% and 30% reruns were not launched. No original data or thesis results outside this analysis were overwritten by the trial.

