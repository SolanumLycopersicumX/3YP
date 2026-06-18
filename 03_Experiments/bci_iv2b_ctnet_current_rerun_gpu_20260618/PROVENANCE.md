# BCI IV-2b CTNet Current Rerun

Date: 2026-06-18

Purpose: rerun the current repository CTNet/EEGTransformer on BCI Competition IV-2b so the interview material uses a result consistent with the current IV-2a rerun.

Command:

```bash
PYTHONPATH=02_Code/EEG_Classification:02_Code/Utils MPLCONFIGDIR=/tmp/matplotlib python 02_Code/Utils/compare_datasets.py --data-dir 08_Old_CTNet_Leftovers/CTNet/mymat_raw --output-dir 03_Experiments/bci_iv2b_ctnet_current_rerun_gpu_20260618 --epochs 100 --batch-size 64 --lr 0.001 --device cuda --subjects 1 2 3 4 5 6 7 8 9 --dataset B
```

Protocol:

- Dataset: BCI Competition IV-2b, legacy pre-epoched `.mat` files.
- Evaluation: subject-dependent, official train/test split through `load_data_subject_dependent`.
- Subjects: 1-9.
- Epoch budget: 100, early stopping enabled by `CTNet_model.ExP`.
- Model source: current `02_Code/EEG_Classification/CTNet_model.py`.

Result:

- Mean accuracy: 85.44%.
- Standard deviation: 9.45%.
- Per-subject accuracies: 71.88, 66.79, 86.25, 89.38, 96.56, 83.12, 91.25, 94.06, 89.69.

Interpretation:

- This rerun is higher than the previous report/log value of 82.87%.
- It should be described as a current-project BCI IV-2b rerun result, separate from the BCI IV-2a ATCNet literature comparison.
