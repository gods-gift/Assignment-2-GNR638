"""
scenario_4_4_corruption.py
GNR638 Assignment-2 | Section 4.4 — Corruption Robustness Evaluation
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image, ImageFilter

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets

from utils import (
    set_seed, MODEL_CONFIGS,
    build_model, build_loaders,
    train_model, evaluate,
    print_model_efficiency,
    TransformSubset, get_val_transform,
)

# ==============================================================
# CONFIG
# ==============================================================

CONFIG = {
    "data_root": "/data1/souradeepd/DL_Vikings/Assignment2_Representation_Transfer_Learning/SD_3_4/train_data",
    "checkpoint_dir": "results/4_4",
    "models": ["resnet50", "densenet121", "efficientnet_b0"],
    "seed": 42,
    "val_split": 0.2,
    "batch_size": 32,
    "num_workers": 4,
    "train_epochs": 30,
    "lr": 1e-4,
    "patience": 5,
    "output_dir": "results/4_4",
}

# ==============================================================
# CORRUPTION TRANSFORMS
# ==============================================================

class GaussianNoiseTensor:
    def __init__(self, sigma):
        self.sigma = sigma

    def __call__(self, t):
        t = t + torch.randn_like(t) * self.sigma
        return torch.clamp(t, 0, 1)

    def __repr__(self):
        return f"GaussianNoise(σ={self.sigma})"


import numpy as np
from PIL import Image

class MotionBlurPIL:
    """Simulated horizontal motion blur."""

    def __init__(self, size=9):
        self.size = size

    def __call__(self, img):

        img_np = np.array(img).astype(np.float32)

        kernel = np.zeros((self.size, self.size))
        kernel[self.size // 2] = np.ones(self.size)
        kernel /= self.size

        pad = self.size // 2

        padded = np.pad(
            img_np,
            ((pad, pad), (pad, pad), (0, 0)),
            mode="reflect"
        )

        out = np.zeros_like(img_np)

        for i in range(img_np.shape[0]):
            for j in range(img_np.shape[1]):
                region = padded[i:i+self.size, j:j+self.size]
                out[i, j] = (region * kernel[..., None]).sum(axis=(0,1))

        out = np.clip(out, 0, 255).astype(np.uint8)

        return Image.fromarray(out)

    def __repr__(self):
        return f"MotionBlur(size={self.size})"


class BrightnessShiftTensor:
    def __init__(self, delta):
        self.delta = delta

    def __call__(self, t):
        return torch.clamp(t + self.delta, 0, 1)

    def __repr__(self):
        return f"BrightnessShift(Δ={self.delta})"


# ==============================================================
# CORRUPTION CATALOGUE
# ==============================================================

def build_corruption_catalogue():

    return {
        "gaussian_σ=0.05":{"pil_extra":[], "tensor_extra":[GaussianNoiseTensor(0.05)]},
        "gaussian_σ=0.10":{"pil_extra":[], "tensor_extra":[GaussianNoiseTensor(0.10)]},
        "gaussian_σ=0.20":{"pil_extra":[], "tensor_extra":[GaussianNoiseTensor(0.20)]},
        "motion_blur":{"pil_extra":[MotionBlurPIL()], "tensor_extra":[]},
        "brightness_-0.5":{"pil_extra":[], "tensor_extra":[BrightnessShiftTensor(-0.5)]},
        "brightness_+0.5":{"pil_extra":[], "tensor_extra":[BrightnessShiftTensor(0.5)]},
    }


# ==============================================================
# DATASET WITH CORRUPTION
# ==============================================================

class CorruptedTransformSubset(Dataset):

    def __init__(self, samples, img_size, pil_extra, tensor_extra):

        self.samples=samples
        self.img_size=img_size
        self.pil_extra=pil_extra
        self.tensor_extra=tensor_extra

        self.mean=[0.485,0.456,0.406]
        self.std=[0.229,0.224,0.225]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        path,label=self.samples[idx]

        img=Image.open(path).convert("RGB")
        img=img.resize((self.img_size,self.img_size), Image.Resampling.BILINEAR)

        for t in self.pil_extra:
            img=t(img)

        t=transforms.PILToTensor()(img)
        t=transforms.ConvertImageDtype(torch.float32)(t)

        for tfm in self.tensor_extra:
            t=tfm(t)

        t=torch.clamp(t,0,1)

        t=transforms.Normalize(self.mean,self.std)(t)

        return t,label


def build_corrupted_loader(samples,img_size,cfg,batch_size,num_workers):

    ds=CorruptedTransformSubset(
        samples,img_size,
        cfg["pil_extra"],
        cfg["tensor_extra"]
    )

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )


# ==============================================================
# CHECKPOINT LOADING
# ==============================================================

def load_checkpoint(model, path, device):

    state=torch.load(path,map_location=device)

    if "state_dict" in state:
        state=state["state_dict"]

    new_state={}

    for k,v in state.items():
        if k.startswith("module."):
            k=k[7:]
        new_state[k]=v

    model.load_state_dict(new_state,strict=False)


def get_trained_model(model_name,cfg,num_classes,device):

    ckpt=os.path.join(cfg["checkpoint_dir"],f"{model_name}_100pct_best.pth")

    if not os.path.exists(ckpt):
        alt=os.path.join(cfg["checkpoint_dir"],f"{model_name}_best.pth")
        if os.path.exists(alt):
            ckpt=alt

    model=build_model(model_name,num_classes,pretrained=True).to(device)

    if os.path.exists(ckpt):

        print("Loading checkpoint:",ckpt)
        load_checkpoint(model,ckpt,device)

    else:

        print("Checkpoint not found — training model")

        img_size=MODEL_CONFIGS[model_name]["img_size"]

        train_loader,val_loader,_=build_loaders(
            cfg["data_root"],
            img_size,
            fraction=1.0,
            val_split=cfg["val_split"],
            seed=cfg["seed"],
            batch_size=cfg["batch_size"],
            num_workers=cfg["num_workers"]
        )

        train_model(
            model,
            train_loader,
            val_loader,
            cfg["train_epochs"],
            cfg["lr"],
            device,
            ckpt_path=ckpt,
            patience=cfg["patience"]
        )

    return model


# ==============================================================
# PLOTTING
# ==============================================================

def plot_model_bars(model_name,results,clean_acc,out_dir):

    names=list(results.keys())

    acc=[v["acc"] for v in results.values()]
    err=[v["error"] for v in results.values()]

    x=np.arange(len(names))

    fig,ax=plt.subplots(1,2,figsize=(14,5))

    ax[0].bar(x,acc)
    ax[0].axhline(clean_acc,color="red",linestyle="--")
    ax[0].set_title(model_name+" accuracy")

    ax[1].bar(x,err)
    ax[1].set_title(model_name+" corruption error")

    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(names,rotation=30)

    plt.tight_layout()

    path=os.path.join(out_dir,f"{model_name}_bars.png")
    plt.savefig(path)
    plt.close("all")


def plot_heatmap(all_results,models,c_names,out_dir):

    matrix=np.array([
        [all_results[m][c]["rel"] for c in c_names]
        for m in models
    ])

    fig,ax=plt.subplots(figsize=(12,5))

    im=ax.imshow(matrix,cmap="RdYlGn",vmin=0.4,vmax=1)

    plt.colorbar(im)

    ax.set_xticks(range(len(c_names)))
    ax.set_xticklabels(c_names,rotation=30)

    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)

    plt.tight_layout()

    path=os.path.join(out_dir,"heatmap.png")
    plt.savefig(path)
    plt.close("all")


# ==============================================================
# MAIN
# ==============================================================

def main():

    cfg=CONFIG

    os.makedirs(cfg["output_dir"],exist_ok=True)

    set_seed(cfg["seed"])

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corruptions=build_corruption_catalogue()

    criterion=nn.CrossEntropyLoss()

    print("\nRunning corruption robustness evaluation")

    _,val_loader,num_classes=build_loaders(
        cfg["data_root"],
        224,
        fraction=1.0,
        val_split=cfg["val_split"],
        seed=cfg["seed"],
        batch_size=1,
        num_workers=0
    )

    val_samples=val_loader.dataset.samples

    all_results={}

    for model_name in cfg["models"]:

        print("\nModel:",model_name)

        img_size=MODEL_CONFIGS[model_name]["img_size"]

        model=get_trained_model(model_name,cfg,num_classes,device)

        model.eval()

        clean_ds=TransformSubset(val_samples,get_val_transform(img_size))

        clean_loader=DataLoader(
            clean_ds,
            batch_size=cfg["batch_size"],
            shuffle=False,
            num_workers=cfg["num_workers"],
            pin_memory=torch.cuda.is_available()
        )

        with torch.no_grad():
            _,clean_acc=evaluate(model,clean_loader,criterion,device)

        print("Clean accuracy:",clean_acc)

        all_results[model_name]={"clean":clean_acc}

        for name,cfg_c in corruptions.items():

            loader=build_corrupted_loader(
                val_samples,
                img_size,
                cfg_c,
                cfg["batch_size"],
                cfg["num_workers"]
            )

            with torch.no_grad():
                _,acc=evaluate(model,loader,criterion,device)

            err=1-acc
            rel=acc/max(clean_acc,1e-8)

            all_results[model_name][name]={"acc":acc,"error":err,"rel":rel}

            print(name,acc)

        corruption_results={
            k:v for k,v in all_results[model_name].items()
            if k!="clean"
        }

        plot_model_bars(
            model_name,
            corruption_results,
            clean_acc,
            cfg["output_dir"]
        )

    c_names=list(corruptions.keys())

    plot_heatmap(
        all_results,
        cfg["models"],
        c_names,
        cfg["output_dir"]
    )

    json_path=os.path.join(cfg["output_dir"],"results.json")

    with open(json_path,"w") as f:
        json.dump(all_results,f,indent=2)

    print("Results saved:",json_path)


if __name__=="__main__":
    main()