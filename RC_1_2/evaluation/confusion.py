import torch
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

def compute_confusion_matrix(model, loader, device):

    model.eval()

    preds = []
    targets = []

    with torch.no_grad():

        for x,y in loader:

            x = x.to(device)

            out = model(x)
            p = out.argmax(1).cpu()

            preds.extend(p.numpy())
            targets.extend(y.numpy())

    cm = confusion_matrix(targets, preds)

    return np.array(cm)

def plot_confusion_matrix(model, model_name, loader, device, config, stage):
    cm = compute_confusion_matrix(model, loader, device)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, cmap="Blues")
    plt.colorbar()
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(f'{config["output_dir"]}/plots/{stage}/{model_name}_confusion.png')
    plt.close()