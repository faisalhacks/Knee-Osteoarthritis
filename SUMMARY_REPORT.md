# Arthritis Image-Analysis Pipeline — Summary Report

**Site:** Harargee Lixaa Zone Health Center
**Deliverable:** Reproducible, offline-capable osteoarthritis image-analysis prototype
**Status:** Working prototype — verified end-to-end on CPU

---

## ⚠️ Read this first

This is a **research prototype, not a medical device.** Every prediction it
produces (e.g. a Kellgren–Lawrence grade) is a research decision-support signal
that **must be reviewed by a qualified clinician**. Before any clinical
interpretation you must:

1. Validate on a representative, correctly labelled **local** dataset.
2. Have a radiologist review borderline and low-confidence (`needs_review=True`) cases.
3. Confirm whatever regulatory/ethics requirements apply locally.

Public Kaggle datasets are demographically different from your patient
population; a model trained on them will not be calibrated for your clinic until
re-validated locally.

---

## What's in the box

```
arthritis_pipeline/
├── notebooks/
│   ├── 01_xray_kl_grading.ipynb      # fully worked example (knee OA, KL 0–4)
│   ├── 02_mri_template.ipynb         # same skeleton, MRI placeholders
│   └── 03_ultrasound_template.ipynb  # same skeleton, ultrasound placeholders
├── src/
│   ├── oa_pipeline.py    # data, model, training, metrics (the core)
│   ├── inference.py      # batch prediction + cohort metrics + review flags
│   └── make_splits.py    # reproducible stratified train/val/test split
└── reports/              # CSV outputs land here
```

## Model choice and why

- **Framework: PyTorch.** Cleaner offline story than TensorFlow — ImageNet
  weights cache locally once and reuse with no internet, and CPU inference is
  well supported, so the same code runs on a clinic laptop or a GPU workstation.
- **Architecture: transfer learning from a pretrained CNN** (`resnet18` default;
  `efficientnet_b0` suggested on GPU). Medical image sets are usually small;
  fine-tuning an ImageNet backbone hugely outperforms training from scratch and
  is light enough for low-resource hardware.
- **One model per modality.** X-ray, MRI and ultrasound have completely
  different image statistics; a single shared model would underperform on all
  three. The notebooks share one skeleton so each modality plugs in cleanly.
- **Primary metric: quadratic-weighted Cohen's kappa.** KL grades are *ordinal*
  — predicting grade 4 when the truth is grade 0 is far worse than predicting 1.
  Weighted kappa captures this; plain accuracy does not. The training loop
  checkpoints the best model by this metric.

## Performance

The pipeline was verified end-to-end on synthetic data on CPU (training,
evaluation, ordinal-kappa checkpointing, Grad-CAM, inference, cohort
summaries — all run). **Real performance numbers will come from your data**;
fill the table below after running Notebook 1 on a Kaggle KL dataset and then on
local data:

| Dataset            | Accuracy | Macro-F1 | Quadratic-weighted κ |
|--------------------|----------|----------|----------------------|
| Public (Kaggle)    | _TBD_    | _TBD_    | _TBD_                |
| Local (validation) | _TBD_    | _TBD_    | _TBD_                |

As a reference point, published knee-OA KL-grading CNNs typically reach roughly
0.6–0.7 weighted kappa — useful for triage and research, not autonomous
diagnosis. Treat anything far above that on a small set as a red flag for
leakage between splits.

## Quantitative outputs (for charting / group comparison)

`inference.predict_folder` returns per-image: predicted grade, predicted label,
confidence, a `needs_review` flag (confidence < 0.60), and the full probability
vector. `inference.cohort_summary` aggregates a group into: n, mean/median
grade, % moderate-to-severe (KL≥2), and % flagged for review. Add `patient_id`
and `date` columns to the CSV to chart grade **over time** or compare **across
patient groups**.

## Transparency

Every run saves its config (`config.json`), validation metrics
(`val_metrics.json`) and weights (`best.pt`) together, so any result is fully
reproducible and auditable. Grad-CAM overlays show where the model looked, which
is the main tool for catching a model that's "right for the wrong reasons."

## How to run

**Verify first (no dataset needed):** `python run_e2e_test.py` trains, evaluates
and runs inference on synthetic data — proof the plumbing works on any machine,
CPU included. This test passes in the shipped build.

**Then, the real workflow** (the only manual step is the Kaggle download, which
needs your Kaggle token — no credentials ship with this project):

1. `python src/fetch_data.py --slug <owner/name> --dst data/xray` — downloads and
   arranges images folder-per-grade, tolerant of how different Kaggle mirrors
   organise their folders.
2. **Train on Modal GPU:** `modal run src/modal_train.py --modality xray` then
   `modal volume get oa-models /xray ./models/xray` to pull the weights back.
   The job is small — one run fits inside Modal's free monthly credit, and the
   best-kappa checkpointing makes it safe under Modal's preemptible GPUs.
3. **Evaluate:** `python src/evaluate.py --model_dir models/xray` writes test
   metrics, a confusion-matrix PNG and Grad-CAM overlays to `reports/`.
4. **Infer offline on the clinic laptop (CPU):** `inference.load_model` +
   `predict_folder` — no internet, no GPU required.

## Handling class imbalance

The public KL dataset is ~40% grade 0 and ~3% grade 4. The training loop computes
inverse-frequency class weights automatically and uses a weighted loss, so the
model can't just predict the majority grade. This is why weighted kappa (not raw
accuracy) is the headline metric.

## How to run offline

1. **Once, with internet:** `pip install torch torchvision timm scikit-learn
   pandas matplotlib pillow nbformat`, then run Notebook 1 once so ImageNet
   weights cache into `models/torch_cache/`.
2. **After that:** everything re-runs offline. Fixed seeds make re-runs match.
3. **To deploy a trained model elsewhere:** copy the relevant `models/<modality>/`
   folder; `inference.load_model` reads weights + config from it.

## Suggested next steps for the local team

1. Download a Kaggle knee-OA KL dataset; run Notebook 1 top to bottom.
2. Assemble a small **locally labelled** validation set (even 100–200 reviewed
   images) and record local performance — this is the number that matters.
3. For MRI/ultrasound, define classes matching your own labelling scheme and
   reuse the templates.
4. Keep a clinician in the loop on every flagged and borderline case.
