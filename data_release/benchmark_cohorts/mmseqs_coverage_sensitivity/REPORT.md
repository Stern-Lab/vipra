# Alignment-coverage sensitivity report

## Original configuration

The preserved workflow runs `mmseqs linclust` at `--min-seq-id 0.3` or `0.5`, `-c 0.7`, `--cov-mode 0`, and `--cluster-mode 2`. Coverage mode 0 requires both query and target coverage to pass. Linclust uses greedy clustering by sequence length; no search sensitivity was set, and the current executable reports the default 21 k-mers per sequence. No E-value override was present, so the default is `1e-3`. The original executable version was not recorded; the audit used MMseqs2 18.8cc5c.

The exact preserved inputs contain 671,022 UniProt-derived sequences, 7,183,060 UniParc viral sequences, and 5,012,710 sequences from the separate SARS-CoV-2 collection. Their sum, 12,866,792, equals the membership-row count of both original cluster resources.

## Headline results

At 30% identity, 27,975/65,122 deduplicated qualified representative pairs (42.96%) have bidirectional coverage below 70%. At 50% identity, the result is 5,181/11,009 (47.06%). Lowering coverage from 70% to 50% admits 15.16% and 14.85% of all qualified pairs; lowering it to 30% admits 27.45% and 24.90%.

In the fixed sensitive-search graph, component counts change as follows:

| Identity | 70% coverage | 50% coverage | 30% coverage |
|---|---:|---:|---:|
| 30% | 3,415 | 2,749 (19.50% fewer) | 2,370 (30.60% fewer) |
| 50% | 6,736 | 6,326 (6.09% fewer) | 6,046 (10.24% fewer) |

Relative to the 70% graph, 50% coverage introduces 1,245 additional direct cross-fold edges at 30% identity and 249 at 50% identity. At 30% coverage the increments are 4,846 and 935. Mixed-fold component counts increase by 40/98 in the 30%-identity analysis and 25/93 in the 50%-identity analysis at the 50%/30% thresholds.

The final folds were built from an existing member-level 50%-coverage clustering, not this representative search. That analysis includes 4,572,914 or 4,538,560 members and produces zero mixed-fold components by construction. It joins 6,512/8,465 supervised clusters in the 30%-identity resource and 4,127/9,183 in the 50%-identity resource.

## Biological interpretation

The 16-pair stratified manual inspection comprises five nested polyprotein/cleavage-product pairs, two partial or truncated records, four shared-region or alternative-product pairs, and five apparently legitimate, comparable-length homologues. This designed inspection set is not a population-frequency estimate. High-identity lower-coverage examples are dominated by ORF1a/ORF1ab, Gag/Gag–Pol, small-T/middle-T, E8–E2, PA-X/PA, and explicit truncated gp120/Env relationships. Legitimate examples include concordantly annotated thymidine kinases, ribonucleotide-reductase small chains, UL25 proteins, and RING-type E3 ubiquitin transferases with divergent termini.

The supported interpretation is: **lowering coverage primarily introduces fragment, nested-polyprotein, shared-region, and alternative-product connections**. Connectivity nevertheless changes materially, especially at 30% identity. A wholesale lower threshold would therefore merge many distinct protein architectures, while the 70% rule also misses a smaller, biologically credible class of full-length homologues with terminal divergence.

## Scope limitation

The representative searches quantify pair coverage and potential graph connectivity consistently at 70%, 50%, and 30%. They are not equivalent to a full member-sequence reclustering. The existing member-level 50% result is included, but no completed member-level 30% result is available; exact all-member repartitioning at 30% coverage remains unresolved.

## Proposed Methods sentence

“MMseqs2 clusters were generated at 30% or 50% sequence identity with 70% bidirectional alignment coverage (`--cov-mode 0`); supplementary sensitive searches without a coverage filter quantified lower-coverage relationships, and benchmark folds were locked using all-member similarity groups at 50% coverage.”

