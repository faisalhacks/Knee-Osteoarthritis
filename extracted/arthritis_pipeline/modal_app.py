"""
modal_app.py
============
Modernised Modal app for the arthritis OA pipeline, compatible with Modal >=1.0
(the old `modal.Mount` API used by src/modal_train.py was removed in 1.x).

Two entrypoints:
  * smoketest  -> generates synthetic KL data ON the Modal GPU and runs
                  train -> evaluate. Needs NO dataset and NO volume upload, so it
                  proves the Modal deployment works end-to-end right now.
  * train      -> real training against a dataset you've uploaded to the
                  `oa-data` volume (see README step 2a).

Run now (synthetic, ~free, no dataset needed):
    modal run modal_app.py::smoketest

Real training (after `modal volume put oa-data ./data/xray /xray`):
    modal run modal_app.py::train --modality xray --epochs 15
    modal volume get oa-models /xray ./models/xray
"""
import modal

app = modal.App("arthritis-oa-train")

# Image: install deps once (cached by Modal). The local src/ tree is added to the
# image so the GPU container runs the EXACT same pipeline code. In Modal 1.x this
# replaces the removed `mounts=[modal.Mount.from_local_dir(...)]` decorator arg.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "timm",
        "scikit-learn", "pandas", "numpy", "pillow",
    )
    .add_local_dir("src", remote_path="/root/src")
)

# Persistent volumes: one for data (you upload), one for outputs (weights).
data_vol = modal.Volume.from_name("oa-data", create_if_missing=True)
model_vol = modal.Volume.from_name("oa-models", create_if_missing=True)

# Auth-free public mirror of the OAI-derived KL0..4 knee-OA set (Mendeley,
# dataset 56rmx5bjcr). ~7.2 GB zip; contains a 224px and a 299px copy. We keep
# only the 224px set to match img_size=224 and keep the volume lean.
MENDELEY_ZIP_URL = (
    "https://data.mendeley.com/public-files/datasets/56rmx5bjcr/files/"
    "205a9a5d-5de5-4f06-8f63-e430ed23ca44/file_downloaded"
)


@app.function(
    image=image,
    timeout=60 * 60 * 2,            # 2h ceiling for download + arrange
    volumes={"/data": data_vol},
)
def ingest_remote(modality: str = "xray", only_224: bool = True):
    """Download the public knee-OA dataset DIRECTLY on Modal and arrange it
    folder-per-grade into the oa-data volume at /data/<modality>/. No Kaggle
    token, no local download — the 7.2 GB pull happens on Modal's fast network."""
    import sys, os, zipfile, urllib.request, shutil
    from pathlib import Path
    sys.path.insert(0, "/root/src")
    import fetch_data as fd  # reuse collect_by_grade + make_splits

    work = Path("/tmp/raw"); work.mkdir(parents=True, exist_ok=True)
    zip_path = work / "KneeXrayData.zip"

    if not zip_path.exists():
        print(f"Downloading dataset (~7.2 GB) from Mendeley ...")
        # Cloudflare in front of Mendeley 403s the default Python-urllib agent;
        # a browser UA gets the 302 -> S3 redirect (urllib follows it).
        req = urllib.request.Request(
            MENDELEY_ZIP_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        )
        with urllib.request.urlopen(req) as r, open(zip_path, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1 << 20)          # 1 MiB
                if not chunk:
                    break
                f.write(chunk); done += len(chunk)
                if total and done % (256 << 20) < (1 << 20):   # ~every 256 MiB
                    print(f"  {done/1e9:.2f}/{total/1e9:.2f} GB")
        print("Download complete.")

    extract = work / "ext"
    if not extract.exists():
        print("Unzipping ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract)
        print("Unzip complete.")

    # Restrict to the 224px subset so the same image isn't bucketed twice
    # (the zip ships both kneeKL224 and kneeKL299 trees under grade folders).
    scan_root = extract
    if only_224:
        for cand in extract.rglob("kneeKL224"):
            if cand.is_dir():
                scan_root = cand
                break
    print("Scanning grade folders under:", scan_root)

    buckets = fd.collect_by_grade(scan_root)
    total = sum(len(v) for v in buckets.values())
    if total == 0:
        raise RuntimeError(f"No grade-labelled images found under {scan_root}")
    print("Images per grade:", {k: len(v) for k, v in buckets.items()})

    dst = Path(f"/data/{modality}")
    if dst.exists():
        shutil.rmtree(dst)
    counts = fd.make_splits(buckets, dst, seed=42)
    for g, c in counts.items():
        print(f"  {g}: {c}")

    data_vol.commit()
    print(f"Ingest complete -> oa-data volume at /{modality}/  (total {total} images)")
    return {"total_images": total,
            "per_grade": {k: len(v) for k, v in buckets.items()}}


@app.function(
    image=image,
    gpu="T4",                       # cheapest GPU; plenty for this job. Use "A100" to go faster.
    timeout=60 * 60 * 3,            # 3h ceiling
    volumes={"/data": data_vol, "/models": model_vol},
)
def train_remote(modality: str = "xray", epochs: int = 15,
                 backbone: str = "resnet18", num_classes: int = 5,
                 tag: str = "", patience: int = 5):
    import sys
    sys.path.insert(0, "/root/src")
    import oa_pipeline as oa

    # `tag` lets a run write to its own model folder (e.g. an efficientnet run)
    # without overwriting a previous backbone's weights. Data always reads from
    # /data/<modality>/.
    out_name = tag or modality
    cfg = oa.RunConfig(
        modality=modality, num_classes=num_classes, backbone=backbone,
        epochs=epochs, data_root=f"/data/{modality}/",
        out_dir=f"/models/{out_name}/",
    )
    print(f"Training {backbone} on Modal GPU. device:", oa.get_device())
    oa.fit(cfg, patience=patience)
    model_vol.commit()              # persist weights so `modal volume get` can fetch them
    print(f"Done. Weights in volume oa-models at /{out_name}/best.pt")


@app.function(
    image=image,
    gpu="T4",
    timeout=60 * 30,                # 30 min ceiling for the smoke test
)
def smoketest_remote(epochs: int = 3):
    """Self-contained proof the Modal GPU path works: synthesise a tiny KL set on
    the container, then train + evaluate. No dataset / volume required."""
    import sys
    from pathlib import Path
    import numpy as np
    from PIL import Image
    sys.path.insert(0, "/root/src")
    import oa_pipeline as oa
    import torch
    from torch.utils.data import DataLoader

    tmp = Path("/tmp/_e2e")
    rng = np.random.default_rng(0)
    for split, n in [("train", 12), ("val", 4), ("test", 4)]:
        for k in range(5):
            d = tmp / split / f"KL{k}"; d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                # grade-correlated brightness => a learnable signal exists
                arr = np.clip(rng.normal(30 + k * 45, 18, (64, 64, 3)), 0, 255)
                Image.fromarray(arr.astype("uint8")).save(d / f"{i}.png")

    cfg = oa.RunConfig(img_size=64, batch_size=8, epochs=epochs,
                       data_root=str(tmp) + "/", out_dir="/tmp/models/_e2e/")
    print("Smoke test on Modal. device:", oa.get_device())
    oa.fit(cfg, patience=epochs)

    _, eval_tf = oa.build_transforms(cfg)
    test_ds = oa.ImageFolderDataset(tmp / "test", eval_tf)
    loader = DataLoader(test_ds, batch_size=8, shuffle=False)
    device = oa.get_device()
    model = oa.build_model(cfg).to(device)
    model.load_state_dict(torch.load("/tmp/models/_e2e/best.pt", map_location=device))
    acc, y, p, _ = oa.evaluate(model, loader, device)
    m = oa.compute_metrics(y, p, cfg.class_names)
    print(f"SMOKE OK  test_acc={m['accuracy']:.3f}  QWK={m['quadratic_weighted_kappa']:.3f}")
    return {"accuracy": m["accuracy"],
            "quadratic_weighted_kappa": m["quadratic_weighted_kappa"]}


@app.function(
    image=image,
    gpu="T4",
    timeout=60 * 30,
    volumes={"/data": data_vol, "/models": model_vol},
)
def evaluate_remote(modality: str = "xray", backbone: str = "resnet18",
                    num_classes: int = 5, tag: str = ""):
    """Score the trained best.pt on the HELD-OUT test split (never seen during
    training/checkpointing). This is the honest benchmark number."""
    import sys, json
    from pathlib import Path
    sys.path.insert(0, "/root/src")
    import oa_pipeline as oa
    import torch
    from torch.utils.data import DataLoader

    out_name = tag or modality
    cfg = oa.RunConfig(modality=modality, num_classes=num_classes,
                       backbone=backbone, data_root=f"/data/{modality}/",
                       out_dir=f"/models/{out_name}/")
    _, eval_tf = oa.build_transforms(cfg)
    test_ds = oa.ImageFolderDataset(Path(cfg.data_root) / "test", eval_tf)
    loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=2)
    device = oa.get_device()
    model = oa.build_model(cfg).to(device)
    model.load_state_dict(
        torch.load(f"/models/{out_name}/best.pt", map_location=device))
    acc, y, p, _ = oa.evaluate(model, loader, device)
    m = oa.compute_metrics(y, p, cfg.class_names)
    print(f"TEST n={len(test_ds)}  acc={m['accuracy']:.4f}  "
          f"macroF1={m['macro_f1']:.4f}  QWK={m['quadratic_weighted_kappa']:.4f}")
    print("per-class F1:",
          {c: round(m["per_class"][c]["f1-score"], 3) for c in cfg.class_names})
    print("confusion_matrix:", m["confusion_matrix"])
    return {"n": len(test_ds), "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "quadratic_weighted_kappa": m["quadratic_weighted_kappa"],
            "per_class_f1": {c: m["per_class"][c]["f1-score"]
                             for c in cfg.class_names},
            "confusion_matrix": m["confusion_matrix"]}


@app.local_entrypoint()
def evaluate(modality: str = "xray", backbone: str = "resnet18", tag: str = ""):
    import json
    result = evaluate_remote.remote(modality, backbone, 5, tag)
    print("TEST METRICS:", json.dumps(result, indent=2))


@app.local_entrypoint()
def train(modality: str = "xray", epochs: int = 15,
          backbone: str = "resnet18", num_classes: int = 5,
          tag: str = "", patience: int = 5):
    train_remote.remote(modality, epochs, backbone, num_classes, tag, patience)


@app.local_entrypoint()
def smoketest(epochs: int = 3):
    result = smoketest_remote.remote(epochs)
    print("Returned from Modal:", result)


@app.local_entrypoint()
def ingest(modality: str = "xray"):
    """Approach 1: download the dataset straight onto Modal (no local copy)."""
    result = ingest_remote.remote(modality)
    print("Ingest result:", result)
