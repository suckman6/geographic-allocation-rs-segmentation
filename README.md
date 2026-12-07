# Geographic Allocation Distortion in Low-Budget Remote-Sensing Segmentation

This release accompanies the study of geographic allocation and held-out segmentation on LandCover.ai and OpenEarthMap. LandCover.ai uses quotas with within-group feature k-center. OpenEarthMap uses uniform within-group filling. Primary comparisons use trained Feature comparators on both datasets.

## Rebuild the publication graphics

Create a Python 3.12 virtual environment, then run:

~~~sh
python -m pip install -r requirements.txt
python scripts/reproduce_paper.py --output build/paper
python -m pytest tests/
~~~

The plotting command reads frozen CSVs and writes six main PDFs to build/paper/figures. It exports the four publication tables verbatim as TeX in build/paper/tables in the following publication order: datasets.tex, baseline.tex, k4_summary.tex and synthesis.tex. The publication PDFs are in figures/main. Supplementary graphics are in figures/supplementary. Derived S7, S13 and S18 tables are retained in reproduction/supplement.

| Figure | Files under figure_data/ |
| --- | --- |
| 1 | figure1_lca_population_cv.csv, oem_fold_statistics.csv |
| 2 | budget_split_effects.csv |
| 3 | figure3_bar_mapping.csv |
| 4 | s18_class_fold_effects.csv |
| 5 | figure5_seed_mapping.csv, figure5_fold_mapping.csv |
| 6 | oem_r2b_fold_summary_frozen.csv |

The archive contains frozen selection identities and numerical results, including K4 and OEM direct comparisons. K4 seeds are nested within geographic folds. The mixed-family historical CM comparison is separate from the direct comparison with Feature. The historical filter admitted the F02 diagnostic-only CM construction. The OEM Feature comparison was completed retrospectively. Historical helper identity and historical selector regeneration remain unresolved.

The selection code exposes k-center, quota allocation and the historical greedy class-matching component. Use the frozen subset manifests to verify publication membership. The evaluation code operates on confusion matrices. The four-fold resampling helper takes paired inputs and a caller-supplied random generator. Publication figures consume frozen summaries.

Training pipelines and model weights are not included in this package. The complete GPU training pipeline was not rerun during packaging. No raw dataset files are redistributed. See data/README.md for licence boundaries. Software is released under the MIT License.
