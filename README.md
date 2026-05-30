# Arthritis Image-Analysis Pipeline

Offline-capable osteoarthritis (knee X-ray, KL-grade) image analysis for
Harargee Lixaa Zone Health Center. Train on Modal GPU, run inference offline on CPU.

> **Research prototype — not a medical device.** See `reports/SUMMARY_REPORT.md`.

## The one step only you can do
The dataset is downloaded from Kaggle, which needs YOUR Kaggle token
(`kaggle.json`). No credentials ship with this project. Everything else is wired
and tested.

## End-to-end flow
```
# 0. verify the whole chain works first (no dataset needed):
python run_e2e_test.py

# 1. get a Kaggle API token -> ~/.kaggle/kaggle.json, then download + arrange:
pip install kaggle
python src/fetch_data.py --slug <owner/dataset-name> --dst data/xray

# 2a. TRAIN ON MODAL (fast, ~free):
pip install modal && modal token new
modal volume create oa-data && modal volume put oa-data ./data/xray /xray
modal run src/modal_train.py --modality xray --epochs 15
modal volume get oa-models /xray ./models/xray      # pull weights back

# 2b. OR train locally (CPU/GPU):
python -c "import sys;sys.path.insert(0,'src');import oa_pipeline as o;\
o.fit(o.RunConfig(data_root='data/xray/',out_dir='models/xray/'))"

# 3. EVALUATE (metrics + confusion matrix + Grad-CAM):
python src/evaluate.py --model_dir models/xray --modality xray

# 4. INFER OFFLINE on the clinic laptop (CPU):
python -c "import sys;sys.path.insert(0,'src');import inference as inf;\
m,c=inf.load_model('models/xray');\
inf.predict_folder(m,c,'path/to/new/images').to_csv('reports/preds.csv')"
```

## Files
- `run_e2e_test.py` — proves the full chain on synthetic data
- `src/fetch_data.py` — Kaggle download + auto folder-per-grade split
- `src/oa_pipeline.py` — data/model/train (weighted loss, early stop, kappa checkpoint)
- `src/modal_train.py` — Modal GPU training wrapper
- `src/evaluate.py` — test metrics, confusion matrix, Grad-CAM
- `src/inference.py` — offline prediction + cohort metrics + review flags
- `src/make_splits.py` — standalone stratified split
- `notebooks/` — 01 X-ray (worked), 02 MRI + 03 ultrasound (templates)
