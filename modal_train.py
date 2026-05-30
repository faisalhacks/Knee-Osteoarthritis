"""
modal_train.py
==============
Train the OA model on Modal's serverless GPU, then pull the trained weights back
so they can be used OFFLINE on a clinic CPU.

Setup (once):
    pip install modal
    modal token new            # opens browser, authenticates

Run:
    # 1. upload your prepared dataset to a Modal Volume (one time):
    modal volume create oa-data
    modal volume put oa-data ./data/xray /xray
    # 2. train (writes best.pt into the oa-models volume):
    modal run modal_train.py --modality xray --epochs 15 --backbone resnet18
    # 3. bring the trained model back to your laptop for offline inference:
    modal volume get oa-models /xray ./models/xray

COST NOTE
---------
This workload is small (fine-tuning a resnet on ~10k 224px images). A single run
is well under an hour on a T4 and comfortably fits Modal's free monthly credit.
GPUs on Modal are preemptible; the training loop checkpoints the best model each
time it improves, so an interruption never loses your best weights.
"""
import modal

app = modal.App("arthritis-oa-train")

# Image: install deps once; cached by Modal for subsequent runs.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch", "torchvision", "timm",
        "scikit-learn", "pandas", "numpy", "pillow",
    )
    # Add src/ into the image so the GPU container runs the exact same pipeline
    # code. Replaces the removed `mounts=[modal.Mount.from_local_dir(...)]`
    # decorator arg (Modal 1.x removed modal.Mount).
    .add_local_dir("src", remote_path="/root/src")
)

# Persistent volumes: one for data (you upload), one for outputs (weights).
data_vol = modal.Volume.from_name("oa-data", create_if_missing=True)
model_vol = modal.Volume.from_name("oa-models", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",                       # cheapest GPU; plenty for this job. Use "A100" to go faster.
    timeout=60 * 60 * 3,            # 3h ceiling
    volumes={"/data": data_vol, "/models": model_vol},
)
def train_remote(modality: str = "xray", epochs: int = 15,
                 backbone: str = "resnet18", num_classes: int = 5):
    import sys
    sys.path.insert(0, "/root/src")
    import oa_pipeline as oa

    cfg = oa.RunConfig(
        modality=modality, num_classes=num_classes, backbone=backbone,
        epochs=epochs, data_root=f"/data/{modality}/",
        out_dir=f"/models/{modality}/",
    )
    print("Training on Modal GPU. device:", oa.get_device())
    oa.fit(cfg)
    model_vol.commit()              # persist weights so `modal volume get` can fetch them
    print("Done. Weights in volume oa-models at /%s/best.pt" % modality)


@app.local_entrypoint()
def main(modality: str = "xray", epochs: int = 15,
         backbone: str = "resnet18", num_classes: int = 5):
    train_remote.remote(modality, epochs, backbone, num_classes)
