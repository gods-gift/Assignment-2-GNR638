import matplotlib.pyplot as plt
import os

def plot_accuracy(history, model_name, output_dir, stage="linear_probe"):
    epochs = [h["epoch"] + 1 for h in history]
    train_accs = [h["train_acc"] for h in history]
    val_accs = [h["val_acc"] for h in history]

    plt.figure()
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs, label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} - Accuracy")
    plt.legend()
    os.makedirs(f"{output_dir}/plots/{stage}", exist_ok=True)
    plt.savefig(f"{output_dir}/plots/{stage}/{model_name}_accuracy.png")
    plt.close()