"""
_base_experiment.py
===================
Shared boilerplate used by all four experiment run scripts.
Each script calls  run_experiment(setup_fn, stage)  with its own
freeze-strategy function.
"""

import torch
from torch.utils.data import DataLoader
import warnings
import inspect
warnings.filterwarnings("ignore", category=FutureWarning)

from utils.seed import set_seed
from utils.io import load_config
from utils.flops import compute_model_complexity
from utils.logger import StageLogger

from training.dataloader import get_dataloaders
from training.finetune_runner import run_finetune

from models.model_factory import create_model

from evaluation.logging import save_metrics
from evaluation.accuracy import plot_accuracy
from evaluation.gradnorm import plot_grad_norm_heatmap, plot_grad_norm_bar
from evaluation.confusion import plot_confusion_matrix
from evaluation.embedding import plot_tsne


def run_experiment(setup_fn, stage: str):
    """
    Parameters
    ----------
    setup_fn : callable  freeze_utils.setup_*  function that receives the model
               and returns a param_stats dict.
    stage    : str       one of  linear_probe | last_block_ft | selective_ft | full_ft
    """

    log = StageLogger()

    log.stage("Loading Configuration")
    config = load_config("configs/config.yaml")

    log.stage("Setting Random Seed")
    set_seed(config["seed"])

    log.stage("Preparing Device")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    log.stage("Loading Dataset")
    train_loader, val_loader = get_dataloaders(config)
    log.done("Dataset Loaded")

    # Shuffle-free loaders for evaluation passes (confusion matrix, t-SNE)
    eval_train_loader = DataLoader(
        train_loader.dataset,
        batch_size=train_loader.batch_size,
        shuffle=False,
        num_workers=0,
    )
    eval_val_loader = DataLoader(
        val_loader.dataset,
        batch_size=val_loader.batch_size,
        shuffle=False,
        num_workers=0,
    )

    for model_name in config["models"]:

        log.stage(f"Model: {model_name}  |  Strategy: {stage}")

        log.step("Building Pretrained Model")
        model = create_model(model_name, config["num_classes"]).to(device)

        log.step("Computing Model Complexity")
        complexity = compute_model_complexity(model, config["dataset"]["img_size"])
        log.info(f"Parameters : {complexity['params']:,}")
        log.info(f"MACs       : {complexity['macs']:,}")
        log.info(f"FLOPs      : {complexity['flops']:,}")

        log.step(f"Applying freeze strategy: {stage}")
        
        if "calib_loader" in inspect.signature(setup_fn).parameters:
            param_stats = setup_fn(model, train_loader, device)
        else:
            param_stats = setup_fn(model)
        log.info(f"Trainable params: {param_stats['trainable_params']:,} "
                 f"({param_stats['pct_unfrozen']:.1f}%)")

        log.step("Training")
        model, history = run_finetune(
            model, train_loader, val_loader, config, device, stage
        )

        # ── Save metrics ───────────────────────────────────────────────────
        # grad_norms in history contain floats; safe for JSON
        metrics = {
            "model":       model_name,
            "stage":       stage,
            "complexity":  complexity,
            "param_stats": param_stats,
            "history":     history,
        }

        save_metrics(
            metrics,
            f'{config["output_dir"]}/metrics/{stage}/{model_name}.json',
        )

        # ── Per-experiment plots ───────────────────────────────────────────
        plot_accuracy(history, model_name, config["output_dir"], stage=stage)

        plot_grad_norm_heatmap(history, model_name, config["output_dir"], stage)
        plot_grad_norm_bar(history, model_name, config["output_dir"], stage)

        plot_confusion_matrix(model, model_name, eval_val_loader,
                              device, config, stage=stage)

        plot_tsne(model, model_name, eval_train_loader,
                  device, config, stage=stage)

        log.done(f"{model_name} [{stage}] finished")

    log.stage("All Models Complete")
    log.timer()