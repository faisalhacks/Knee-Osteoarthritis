"""Generate the deliverable notebooks with nbformat (clean, well-commented)."""
import nbformat as nbf
from pathlib import Path

OUT = Path("notebooks"); OUT.mkdir(exist_ok=True)

def md(t): return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)

# ---- Notebook 1: X-ray KL-grade (the fully worked example) ----------------- #
nb1 = nbf.v4.new_notebook()
nb1.cells = [
md("""# Notebook 1 — Knee X-ray Osteoarthritis: Kellgren–Lawrence Grading
**Harargee Lixaa Zone Health Center — Arthritis Research Pipeline**

> ⚠️ **Research prototype, not a medical device.** Predicted KL grades are
> research decision-support only and must be reviewed by a clinician. Clinical
> use requires local validation on a representative, labelled local dataset.

This notebook is the fully worked example. Notebooks 2 (MRI) and 3 (ultrasound)
reuse the same skeleton — point them at labelled data and run.

**Runs offline on CPU or a single GPU.** Heavy lifting lives in `src/`."""),
md("""## 0. Environment
Install once *with internet*, then everything re-runs offline. Pretrained
ImageNet weights are cached to `TORCH_HOME` on first download and reused after."""),
code("""# !pip install torch torchvision timm scikit-learn pandas matplotlib pillow
import sys, os
sys.path.insert(0, "../src")
os.environ.setdefault("TORCH_HOME", os.path.abspath("../models/torch_cache"))
import oa_pipeline as oa
from oa_pipeline import RunConfig
print("device:", oa.get_device())"""),
md("""## 1. Data
**Expected Kaggle source:** search Kaggle for *"Knee Osteoarthritis Severity
Grading"* / *"Digital Knee X-ray KL grade"*. Download once, unzip, and arrange
as folder-per-grade:

```
data/xray/
  train/  KL0/ KL1/ KL2/ KL3/ KL4/
  val/    KL0/ ...
  test/   KL0/ ...
```
If your download has a single folder, use `src/make_splits.py` to create an
80/10/10 stratified split (seeded, reproducible)."""),
code("""cfg = RunConfig(
    modality="xray", task="kl_grade", num_classes=5,
    backbone="resnet18",   # small + CPU-friendly. Try 'efficientnet_b0' on GPU.
    img_size=224, batch_size=16, epochs=15, seed=42,
    data_root="../data/xray/", out_dir="../models/xray/",
)
cfg"""),
md("""## 2. Train
Best checkpoint is chosen by **quadratic-weighted kappa**, the standard metric
for ordinal grades like KL (being off by 2 grades is penalised more than by 1).
Weights, config and validation metrics are saved to `out_dir`."""),
code("""model = oa.fit(cfg)"""),
md("""## 3. Evaluate on the held-out test set
Reports accuracy, macro-F1, quadratic-weighted kappa, a per-class breakdown and
a confusion matrix."""),
code("""import json
from torch.utils.data import DataLoader
_, eval_tf = oa.build_transforms(cfg)
test_ds = oa.ImageFolderDataset(cfg.data_root + "test", eval_tf)
test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

import torch
model.load_state_dict(torch.load(cfg.out_dir + "best.pt", map_location="cpu"))
acc, y, p, probs = oa.evaluate(model, test_loader, oa.get_device())
metrics = oa.compute_metrics(y, p, cfg.class_names)
print(f"accuracy={metrics['accuracy']:.3f}  "
      f"macro_f1={metrics['macro_f1']:.3f}  "
      f"QWK={metrics['quadratic_weighted_kappa']:.3f}")"""),
code("""# Confusion matrix
import numpy as np, matplotlib.pyplot as plt
cm = np.array(metrics["confusion_matrix"])
fig, ax = plt.subplots(figsize=(5,4))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(5)); ax.set_yticks(range(5))
ax.set_xticklabels(cfg.class_names); ax.set_yticklabels(cfg.class_names)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
for i in range(5):
    for j in range(5):
        ax.text(j, i, cm[i,j], ha="center",
                color="white" if cm[i,j] > cm.max()/2 else "black")
ax.set_title("KL grade — confusion matrix"); plt.colorbar(im); plt.tight_layout()"""),
md("""## 4. Explainability — Grad-CAM
Overlays show *where* the model looked. Essential for clinician trust: a model
attending to the joint space is believable; one attending to image borders is not."""),
code("""# Lightweight Grad-CAM on the final conv block.
import torch, numpy as np, matplotlib.pyplot as plt
from PIL import Image

def grad_cam(model, img_tensor, target_layer):
    feats, grads = {}, {}
    h1 = target_layer.register_forward_hook(lambda m,i,o: feats.__setitem__("v", o))
    h2 = target_layer.register_full_backward_hook(lambda m,gi,go: grads.__setitem__("v", go[0]))
    model.eval()
    out = model(img_tensor); cls = out.argmax(1)
    model.zero_grad(); out[0, cls].backward()
    w = grads["v"].mean(dim=(2,3), keepdim=True)
    cam = torch.relu((w * feats["v"]).sum(1)).squeeze().detach().cpu().numpy()
    h1.remove(); h2.remove()
    cam = (cam - cam.min()) / (cam.ptp() + 1e-8)
    return cam, int(cls)

# Example on one test image (resnet18 -> model.layer4 is the last conv block)
img, _ = test_ds[0]
cam, cls = grad_cam(model, img.unsqueeze(0), model.layer4)
plt.imshow(img.permute(1,2,0).numpy()*0.2+0.5)
plt.imshow(np.array(Image.fromarray((cam*255).astype('uint8')).resize((224,224))),
           cmap="jet", alpha=0.45)
plt.title(f"Grad-CAM — predicted {cfg.class_names[cls]}"); plt.axis("off")"""),
md("""## 5. Quantitative outputs for tracking & comparison
Per-image predictions + cohort summary. Save the CSV and append a `patient_id`
and `date` column to chart KL grade **over time** or **across patient groups**."""),
code("""import inference as inf
m, c = inf.load_model(cfg.out_dir)
preds = inf.predict_folder(m, c, cfg.data_root + "test/KL3")  # any folder of images
preds.to_csv("../reports/xray_predictions.csv", index=False)
display(preds.head())
display(inf.cohort_summary(preds))"""),
md("""## 6. Handoff notes
- Trained weights + config + metrics are in `../models/xray/` — copy this folder
  to deploy the model elsewhere offline.
- To re-run end to end on a new machine: install deps once online, then run all
  cells. Fixed seeds make results reproducible.
- **Before any clinical interpretation:** validate on local data and have a
  radiologist review flagged (`needs_review=True`) and borderline cases.""")
]
nbf.write(nb1, OUT / "01_xray_kl_grading.ipynb")

# ---- Notebooks 2 & 3: same skeleton, modality-specific notes --------------- #
def make_modality_nb(modality, title, notes):
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md(f"""# Notebook — {title}
**Harargee Lixaa Zone Health Center — Arthritis Research Pipeline**

> ⚠️ Research prototype, not a medical device. Clinician review + local
> validation required before any clinical use.

Same skeleton as Notebook 1. {notes}"""),
        code("""import sys, os
sys.path.insert(0, "../src")
os.environ.setdefault("TORCH_HOME", os.path.abspath("../models/torch_cache"))
import oa_pipeline as oa
from oa_pipeline import RunConfig"""),
        md(f"""## Data
Arrange labelled {modality} images folder-per-class under
`data/{modality}/{{train,val,test}}/<CLASS>/`. Define the classes that match
your local labelling scheme (e.g. presence/absence of synovitis, effusion grade)."""),
        code(f"""cfg = RunConfig(
    modality="{modality}", task="CHANGE_ME",
    num_classes=2,                       # set to your label count
    class_names=["normal", "abnormal"],  # set to your labels
    backbone="resnet18", img_size=224, batch_size=16, epochs=15, seed=42,
    data_root="../data/{modality}/", out_dir="../models/{modality}/",
)
cfg"""),
        code("""model = oa.fit(cfg)   # trains; saves best checkpoint by weighted kappa"""),
        md("""## Evaluate / Grad-CAM / cohort metrics
Reuse sections 3–5 of Notebook 1 verbatim — the code is modality-agnostic.""")
    ]
    nbf.write(nb, OUT / f"0{'2' if modality=='mri' else '3'}_{modality}_template.ipynb")

make_modality_nb("mri", "MRI Arthritis Findings (template)",
    "MRI shows soft tissue (synovitis, effusion, cartilage) X-ray cannot. "
    "Define classes to match what your MRI sequences actually show.")
make_modality_nb("ultrasound", "Ultrasound Arthritis Findings (template)",
    "Ultrasound is operator-dependent; label carefully and note the probe/preset. "
    "Power-Doppler synovitis grading is a common target.")

print("notebooks written:", [p.name for p in OUT.glob("*.ipynb")])
