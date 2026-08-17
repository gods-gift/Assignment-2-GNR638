import torch
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def extract_embeddings(model, loader, device):

    model.eval()

    feats = []
    labels = []

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)

            f = model.forward_features(x)

            # global average pooling
            # t-SNE performs worse when the no. of dimensions is too large
            f = torch.mean(f, dim=(2,3))

            feats.append(f.cpu())
            labels.append(y)

    feats = torch.cat(feats).numpy()
    labels = torch.cat(labels).numpy()

    return feats, labels

def compute_tsne(features):

    tsne = TSNE(n_components=2, perplexity=30)

    return tsne.fit_transform(features)

def plot_tsne(model, model_name, loader, device, config, stage):
    feats, labels = extract_embeddings(model, loader, device)
    tsne_coords = compute_tsne(feats)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=labels, cmap="tab20", s=5)
    plt.colorbar(scatter)
    plt.title(f"{model_name} - t-SNE")
    plt.tight_layout()
    plt.savefig(f'{config["output_dir"]}/plots/{stage}/{model_name}_tsne.png')
    plt.close()