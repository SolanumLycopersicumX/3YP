# BCI IV-2a CTNet Current Rerun

Date: 2026-06-18

Purpose: rerun the current repository CTNet/EEGTransformer on BCI Competition IV-2a because the original 73.80% report result may not reflect the current experiment state.

Command:

```bash
PYTHONPATH=02_Code/EEG_Classification:02_Code/Utils MPLCONFIGDIR=/tmp/matplotlib python 02_Code/Utils/compare_datasets.py --data-dir 08_Old_CTNet_Leftovers/CTNet/mymat_raw --output-dir 03_Experiments/bci_iv2a_ctnet_current_rerun_gpu_20260618 --epochs 100 --batch-size 64 --lr 0.001 --device cuda --subjects 1 2 3 4 5 6 7 8 9 --dataset A
```

Protocol:

- Dataset: BCI Competition IV-2a, legacy pre-epoched `.mat` files.
- Evaluation: subject-dependent, official train/test split through `load_data_subject_dependent`.
- Subjects: 1-9.
- Epoch budget: 100, early stopping enabled by `CTNet_model.ExP`.
- Model source: current `02_Code/EEG_Classification/CTNet_model.py`.

Result:

- Mean accuracy: 78.09%.
- Standard deviation: 7.20%.
- Per-subject accuracies: 82.99, 70.14, 86.11, 77.43, 72.22, 64.93, 87.15, 78.82, 82.99.

Interpretation:

- This rerun is higher than the original report value of 73.80%.
- It is still below the ATCNet BCI IV-2a literature result of 80.5%, so it should not be described as SOTA.
- It is suitable for interview phrasing as a current-project IV-2a rerun result.
