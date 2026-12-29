# `generative_model/`

Code for the generative (beta) model analyses (Supplementary Information) should be saved here.

### Contents
- `code/run_generative_model_pipeline.sh`: runs every script below in order.
- `code/001_generate_synthetic_cascades.py`: generates synthetic ground-truth cascades for each beta value.
- `code/002_reconstruct_synthetic_tid.py`: reconstructs the synthetic cascades with TID.
- `code/003_calculate_tid_jaccard.py`: compares the TID reconstructions with the ground truth.
