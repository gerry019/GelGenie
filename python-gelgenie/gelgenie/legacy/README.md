# Legacy code

Code kept for reference and reproducibility only. None of it is installed with the `gelgenie` package,
it is not maintained, and it is not updated when the rest of the package changes, so imports may break.

**Do not run or import these scripts without reading them first.** Several run hardcoded file operations
(moving, renaming or overwriting files in fixed folders) as soon as they are imported.

- `data_scripts/`: one-off dataset preparation scripts from the original GelGenie paper (train/val/test
  splitting, QuPath mask renaming, GelAnalyzer export conversion, augmentation previews).
- `eddie/`: batch-job template and helpers for the University of Edinburgh EDDIE cluster
  (formerly the `gen_eddie_qsub` and `pull_model` commands).
- `nnunet_scripting_analysis/`: dataset conversion, inference, TorchScript packaging and plotting
  scripts for the nnU-Net comparison in the original paper.
- `notebook_testing_and_evaluation/`: scratch Jupyter notebooks from early development.
