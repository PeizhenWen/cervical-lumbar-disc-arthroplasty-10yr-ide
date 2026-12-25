# Long-Term Reoperation After Cervical and Lumbar Disc Arthroplasty and Emerging Post-Market Osteolysis Across FDA Regulatory Pathways

Reproducible regulatory data-harvesting scripts, milestone-anchored interval-censored survival and MAUDE disproportionality analyses in Python and R, figure-generation scripts, and frozen aggregate summary tables accompanying the study above. All analyses rely exclusively on open-access US FDA PMA/SSED, openFDA MAUDE/recall, and PubMed public datasets.

## Contents

### `code/`
- `code/01_expand_primary_data.py`
- `code/02_fetch_pubmed_ide_corpus.py`
- `code/02b_fetch_targeted_pivotal_pmids.py`
- `code/02c_fetch_pivotal_pubs_fixed.py`
- `code/03_master_analysis.py`
- `code/04_r_crosscheck.R`
- `code/05_generate_figures.py`
- `code/tnr_nogrid_mpl.py`

### `results/`
- `results/frozen_ide_23_cohorts.csv`
- `results/frozen_maude_mjo_6257.csv`
- `results/frozen_milestone_intervals_adjacent.csv`
- `results/frozen_milestone_intervals_adjacent_nonrandomized.csv`
- `results/frozen_milestone_intervals_external_sens.csv`
- `results/frozen_milestone_intervals_index.csv`
- `results/frozen_recalls_15.csv`
- `results/frozen_ssed_journal_pairs.csv`
- `results/master_results.json`
- `results/r_crosscheck_results.json`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and R dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify file integrity against `environment/manifest_sha256.json`.
3. Execute the data-acquisition, statistical analysis, cross-verification, and figure-generation scripts in order:

```bash
python3 code/01_expand_primary_data.py
python3 code/02_fetch_pubmed_ide_corpus.py && python3 code/02b_fetch_targeted_pivotal_pmids.py && python3 code/02c_fetch_pivotal_pubs_fixed.py
python3 code/03_master_analysis.py && Rscript code/04_r_crosscheck.R
python3 code/05_generate_figures.py
```

## License

Released under the MIT License. See `LICENSE` for details.
