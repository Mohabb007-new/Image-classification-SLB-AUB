"""
training_utils.py
=================
Model creation, transfer-learning freeze strategy, training/validation loops,
MLflow integration, and inference utilities.

Extracted from:
  - timm_code.ipynb, PEFT-tuning.ipynb (LoRA/adapter variant),
    models-hyperparameterstuning.ipynb, CNN_models_code.ipynb,
    Plantclef-code.ipynb, organs_evaluation.ipynb, inat-test.ipynb
"""

import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
from tqdm.auto import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, classification_report


# ---------------------------------------------------------------------------
# Model creation
# ---------------------------------------------------------------------------

def build_timm_model(model_name, num_classes=102, drop_path_rate=0.0):
    """Create a TIMM model with a fresh classification head.

    Parameters
    ----------
    model_name : str
        TIMM model identifier, e.g. ``"convnextv2_tiny"`` or
        ``"timm/vit_small_patch16_384.augreg_in21k_ft_in1k"``.
    num_classes : int
    drop_path_rate : float
    """
    from timm import create_model

    return create_model(
        model_name,
        pretrained=True,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
    )


def build_hf_model(checkpoint, num_classes=102):
    """Load a HuggingFace AutoModelForImageClassification.

    Works for ConvNextV2ForImageClassification, TimmWrapperForImageClassification,
    ViTForImageClassification, etc.

    Parameters
    ----------
    checkpoint : str
        HuggingFace Hub model ID or local path.
    num_classes : int
    """
    from transformers import AutoModelForImageClassification

    return AutoModelForImageClassification.from_pretrained(
        checkpoint,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,
    )


def build_cnn_model(model_fn, weights, num_classes=102):
    """Instantiate a torchvision CNN and replace its final linear layer.

    Supports AlexNet, VGG, ResNet, Inception_V3, DenseNet, and ConvNeXt.
    Head replacement logic mirrors CNN_models_code.ipynb.

    Parameters
    ----------
    model_fn : callable
        E.g. ``torchvision.models.resnet50``.
    weights : torchvision Weights enum
        E.g. ``ResNet50_Weights.DEFAULT``.
    num_classes : int

    Returns
    -------
    model : nn.Module
        Model with head replaced; all weights are still trainable — call
        ``freeze_backbone`` afterwards if desired.
    """
    model = model_fn(weights=weights)
    name = type(model).__name__.lower()

    if any(n in name for n in ["alexnet", "vgg"]):
        model.classifier[-1] = nn.Linear(
            model.classifier[-1].in_features, num_classes
        )
    elif any(n in name for n in ["resnet", "inception"]):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif "densenet" in name:
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif "convnext" in name:
        model.classifier[2] = nn.Linear(
            model.classifier[2].in_features, num_classes
        )
    else:
        raise ValueError(f"Unsupported torchvision model type: {name}")

    return model


# ---------------------------------------------------------------------------
# Transfer-learning freeze strategy
# ---------------------------------------------------------------------------

def freeze_backbone(model, unfreeze_last_n_stages=1):
    """Freeze all parameters, then selectively unfreeze the head and last
    N stages/blocks.

    Handles all architecture families used in this project:

    * TIMM ConvNeXt / EfficientFormer  → ``model.stages``
    * TIMM ViT                         → ``model.blocks``
    * HuggingFace ConvNextV2           → ``model.convnextv2.encoder.stages``
    * HuggingFace-wrapped TIMM ViT     → ``model.timm_model.blocks / .head``
    * Torchvision (AlexNet, VGG,
      ResNet, DenseNet, ConvNeXt)      → ``model.features`` children list

    Parameters
    ----------
    model : nn.Module
    unfreeze_last_n_stages : int
        Number of stage/block groups (from the end) to unfreeze.
    """
    # 1. Freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # 2. Unfreeze head — try attribute names in order of prevalence
    head = None
    for head_attr in ["head", "classifier", "fc"]:
        head = getattr(model, head_attr, None)
        if head is None:
            inner = getattr(model, "timm_model", None)
            if inner is not None:
                head = getattr(inner, head_attr, None)
        if head is not None:
            for p in head.parameters():
                p.requires_grad = True
            break

    # 3. Unfreeze last N stages/blocks
    stage_container = None

    if hasattr(model, "stages"):                        # TIMM ConvNeXt-style
        stage_container = list(model.stages)
    elif hasattr(model, "blocks"):                      # TIMM ViT-style
        stage_container = list(model.blocks)
    elif hasattr(model, "convnextv2"):                  # HuggingFace ConvNextV2
        stage_container = list(model.convnextv2.encoder.stages)
    elif hasattr(model, "timm_model"):                  # HF-wrapped TIMM
        inner = model.timm_model
        if hasattr(inner, "stages"):
            stage_container = list(inner.stages)
        elif hasattr(inner, "blocks"):
            stage_container = list(inner.blocks)
    elif hasattr(model, "features"):                    # Torchvision backbone
        stage_container = list(model.features.children())

    if stage_container is not None:
        for stage in stage_container[-unfreeze_last_n_stages:]:
            for p in stage.parameters():
                p.requires_grad = True


# ---------------------------------------------------------------------------
# Training and validation helpers
# ---------------------------------------------------------------------------

def _get_logits(outputs):
    """Extract raw logit tensor from model output regardless of model type."""
    if hasattr(outputs, "logits"):
        return outputs.logits
    elif isinstance(outputs, (tuple, list)):
        return outputs[0]
    return outputs


def train_one_epoch(
    model, loader, optimizer, criterion, device, epoch, num_epochs,
    use_logits_attr=False
):
    """Run a single training epoch.

    Parameters
    ----------
    use_logits_attr : bool
        Set ``True`` for HuggingFace models whose forward returns an object
        with a ``.logits`` attribute.

    Returns
    -------
    (avg_loss, accuracy) : (float, float)
    """
    model.train()
    total_loss = correct = total = 0

    bar = tqdm(
        loader,
        desc=f"Epoch {epoch + 1}/{num_epochs} [Train]",
        leave=True,
    )
    for inputs, labels in bar:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        logits = _get_logits(outputs) if use_logits_attr else outputs
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        _, predicted = torch.max(logits, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        total_loss += loss.item()

        bar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct / total:.4f}")

    return total_loss / len(loader), correct / total


def validate(model, loader, criterion, device, use_logits_attr=False):
    """Run a single validation pass.

    Returns
    -------
    (avg_loss, accuracy) : (float, float)
    """
    model.eval()
    total_loss = correct = total = 0

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            logits = _get_logits(outputs) if use_logits_attr else outputs
            loss = criterion(logits, labels)

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    return total_loss / len(loader), correct / total


def run_training_loop(
    model,
    train_loader,
    val_loader,
    num_epochs=30,
    lr=5e-5,
    weight_decay=0.05,
    run_name="run",
    experiment_name=None,
    dagshub_repo_owner=None,
    dagshub_repo_name=None,
    extra_params=None,
    use_logits_attr=False,
    scheduler=None,
    mixup_fn=None,
):
    """Full training loop with MLflow logging.

    Covers the ``mlflow.start_run(...)`` block that appears identically in
    all 7 training notebooks (timm_code, PEFT-tuning, hyperparameterstuning,
    CNN_models_code, Vit_code, Vit_code_noaug, Plantclef-code,
    Augmentation code.ipynb).

    Parameters
    ----------
    model : nn.Module
    train_loader, val_loader : DataLoader
    num_epochs : int
    lr : float
    weight_decay : float
    run_name : str
        MLflow run name.
    experiment_name : str or None
        MLflow experiment name. If ``None``, uses the active experiment.
    dagshub_repo_owner : str or None
        If provided together with ``dagshub_repo_name``, initialises DagShub.
    dagshub_repo_name : str or None
    extra_params : dict or None
        Additional key-value pairs logged to MLflow as params (e.g. model
        name, description, augmentation pipeline).
    use_logits_attr : bool
        Pass ``True`` for HuggingFace models.
    scheduler : LR scheduler or None
        Called as ``scheduler.step()`` after each epoch if provided.
    mixup_fn : timm Mixup or None
        When provided, applies MixUp/CutMix to each batch and uses
        ``SoftTargetCrossEntropy`` as the loss.  From Augmentation code.ipynb.

    Returns
    -------
    model : nn.Module
        The trained model (still on device).
    """
    if dagshub_repo_owner and dagshub_repo_name:
        import dagshub
        dagshub.init(
            repo_owner=dagshub_repo_owner,
            repo_name=dagshub_repo_name,
            mlflow=True,
        )

    if experiment_name:
        mlflow.set_experiment(experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if mixup_fn is not None:
        from timm.loss import SoftTargetCrossEntropy
        criterion = SoftTargetCrossEntropy()
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": num_epochs,
            "optimizer": "AdamW",
            "mixup": mixup_fn is not None,
        })
        if extra_params:
            mlflow.log_params(extra_params)

        for epoch in range(num_epochs):
            # --- Training ---
            model.train()
            total_loss = correct = total = 0
            bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]", leave=True)
            for inputs, targets in bar:
                inputs, targets = inputs.to(device), targets.to(device)
                if mixup_fn is not None:
                    inputs, targets = mixup_fn(inputs, targets)
                outputs = model(inputs)
                logits = _get_logits(outputs) if use_logits_attr else outputs
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                total_loss += loss.item()
                # accuracy only meaningful without soft labels
                if mixup_fn is None:
                    _, predicted = torch.max(logits, 1)
                    correct += (predicted == targets).sum().item()
                    total += targets.size(0)
                bar.set_postfix(loss=f"{loss.item():.4f}")

            train_loss = total_loss / len(train_loader)
            train_acc  = correct / total if total > 0 else 0.0

            # --- Validation (always hard labels) ---
            val_loss, val_acc = validate(
                model, val_loader, nn.CrossEntropyLoss(), device, use_logits_attr,
            )

            print(
                f"Epoch {epoch + 1}/{num_epochs}: "
                f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
                f"Val Loss={val_loss:.4f} Acc={val_acc:.4f}"
            )
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_acc,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                },
                step=epoch + 1,
            )

            if scheduler is not None:
                scheduler.step()

        mlflow.pytorch.log_model(model, "model")

    return model


# ---------------------------------------------------------------------------
# MLflow model loading
# ---------------------------------------------------------------------------

def load_mlflow_model(
    run_id,
    artifact_path="model",
    dagshub_repo_owner=None,
    dagshub_repo_name=None,
):
    """Load a PyTorch model saved by MLflow, optionally via DagShub.

    Appears in every evaluation cell across all notebooks.

    Parameters
    ----------
    run_id : str
        MLflow run ID, e.g. ``"8341de792f7d40e194629e96d2ef42ae"``.
    artifact_path : str
        Artifact name used when saving, default ``"model"``.
    dagshub_repo_owner : str or None
    dagshub_repo_name : str or None

    Returns
    -------
    model : nn.Module
        Model loaded onto the best available device and set to eval mode.
    device : torch.device
    """
    if dagshub_repo_owner and dagshub_repo_name:
        import dagshub
        dagshub.init(
            repo_owner=dagshub_repo_owner,
            repo_name=dagshub_repo_name,
            mlflow=True,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/{artifact_path}")
    model.to(device).eval()
    print(f"Model loaded from run {run_id} | Device: {device}")
    return model, device


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def get_logits(outputs):
    """Safely extract logit tensor from raw PyTorch, HuggingFace, or tuple
    model outputs.

    From inat-test.ipynb and organs_evaluation.ipynb.
    """
    if hasattr(outputs, "logits"):
        return outputs.logits
    elif isinstance(outputs, (tuple, list)):
        return outputs[0]
    return outputs


def run_inference(model, loader, device, label_map=None, logit_indices=None):
    """Standard inference loop.

    Parameters
    ----------
    model : nn.Module
    loader : DataLoader
    device : torch.device
    label_map : dict or None
        Optional ``{raw_pred_idx -> remapped_idx}`` for cross-dataset
        evaluation (pattern from inat-test.ipynb).
    logit_indices : torch.Tensor or None
        If provided, only these column indices of the logit tensor are
        considered before argmax.  The predicted index is then in the
        0..len(logit_indices)-1 space.  Used in organ evaluation to
        restrict scoring to species present in the training set, avoiding
        false predictions from unseen-species logit columns dominating.

    Returns
    -------
    (all_preds, all_targets) : (np.ndarray, np.ndarray)
        ``all_targets`` are raw loader labels; remap with ``label_map``
        or a ``test_to_common`` dict in the caller if needed.
    """
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = get_logits(model(inputs))

            if logit_indices is not None:
                preds = logits[:, logit_indices].argmax(dim=1).cpu().numpy()
            else:
                preds = torch.argmax(logits, dim=1).cpu().numpy()

            if label_map is not None:
                preds = np.array([label_map.get(int(p), -1) for p in preds])

            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    return np.array(all_preds), np.array(all_targets)


def print_metrics(all_targets, all_preds, class_names=None, digits=4):
    """Print accuracy and a full classification report.

    Returns
    -------
    accuracy : float
    """
    acc = accuracy_score(all_targets, all_preds)
    print(f"Accuracy: {acc:.4f}")
    print(
        classification_report(
            all_targets,
            all_preds,
            target_names=class_names,
            digits=digits,
            zero_division=0,
        )
    )
    return acc
