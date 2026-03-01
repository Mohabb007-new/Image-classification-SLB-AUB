"""
data_utils.py
=============
Dataset classes, data I/O, DataLoader factory, augmentation transforms,
and image/folder cleaning utilities.

Extracted from:
  - timm_code.ipynb, PEFT-tuning.ipynb, Augmentation_*.ipynb,
    models-hyperparameterstuning.ipynb, CNN_models_code.ipynb,
    Cleaning_duplicates_code.ipynb, organs_evaluation.ipynb,
    Augmentation code.ipynb
"""

import os
import random
import unicodedata

import numpy as np
import torch
import torch.utils.data
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image, ImageOps
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Dataset classes
# ---------------------------------------------------------------------------

class TensorFolderDataset(torch.utils.data.Dataset):
    """Load a directory of .pt files saved by save_tensor_dataset.

    Each file must be a dict with keys ``pixel_values`` and ``label``.
    """

    def __init__(self, folder):
        self.file_paths = [
            os.path.join(folder, f)
            for f in sorted(os.listdir(folder))
            if f.endswith(".pt")
        ]

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        data = torch.load(self.file_paths[idx], weights_only=False)
        return data["pixel_values"], data["label"]


class TransformedSubset(Dataset):
    """Apply a transform to an existing ``torch.utils.data.Subset``.

    Useful when you want to filter a dataset (e.g. only keep species present
    in training) but still apply a val/test transform.  From
    Augmentation code.ipynb.
    """

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        img, label = self.subset[index]
        if self.transform:
            img = self.transform(img)
        return img, label


class CachedDataset(torch.utils.data.Dataset):
    """Wrap a pre-built list of (tensor, label) tuples held in memory.

    Used in CNN_models_code.ipynb to avoid repeated disk I/O.
    """

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


# ---------------------------------------------------------------------------
# Data I/O
# ---------------------------------------------------------------------------

def save_tensor_dataset(dataset, output_dir):
    """Serialize a preprocessed PyTorch dataset to individual .pt files.

    Each file stores ``{"pixel_values": tensor, "label": int}``.
    Files are named ``00000.pt``, ``00001.pt``, … in iteration order.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Any dataset that yields (image_tensor, label) pairs.
    output_dir : str
        Destination directory (created if it does not exist).
    """
    os.makedirs(output_dir, exist_ok=True)
    for idx, (image_tensor, label) in tqdm(
        enumerate(dataset), total=len(dataset), desc=f"Saving to {output_dir}"
    ):
        save_path = os.path.join(output_dir, f"{idx:05d}.pt")
        torch.save({"pixel_values": image_tensor, "label": label}, save_path)


def set_seed(seed: int = 42):
    """Seed Python, NumPy, and PyTorch for full reproducibility.

    From Augmentation code.ipynb (``set_seed``).  Also configures
    DataLoader workers via the returned ``worker_init_fn``.

    Returns
    -------
    worker_init_fn : callable
        Pass to ``DataLoader(worker_init_fn=...)`` for seeded workers.
    generator : torch.Generator
        Pass to ``DataLoader(generator=...)`` for seeded shuffling.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    generator = torch.Generator()
    generator.manual_seed(seed)

    def worker_init_fn(worker_id):
        np.random.seed(seed + worker_id)
        random.seed(seed + worker_id)

    return worker_init_fn, generator


def make_loaders(
    train_dataset,
    val_dataset,
    batch_size=16,
    num_workers=0,
    seed=None,
):
    """Build train and validation DataLoaders.

    Parameters
    ----------
    train_dataset, val_dataset : Dataset
        Pre-built datasets (TensorFolderDataset, ImageFolder, CachedDataset, …).
    batch_size : int
    num_workers : int
    seed : int or None
        When provided, seeds PyTorch, NumPy, and random for reproducibility
        and passes a Generator to the train DataLoader.

    Returns
    -------
    (train_loader, val_loader)
    """
    generator = None
    worker_init_fn = None

    if seed is not None:
        import random
        import numpy as np

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        generator = torch.Generator()
        generator.manual_seed(seed)

        def _worker_init(worker_id):
            np.random.seed(seed + worker_id)
            random.seed(seed + worker_id)

        worker_init_fn = _worker_init

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        worker_init_fn=worker_init_fn,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Transforms / Augmentation
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_train_transform(
    img_size=384,
    brightness=0.6,
    contrast=0.6,
    saturation=0.6,
    hue=0.0,
):
    """Standard training augmentation pipeline used across all training notebooks.

    RandomResizedCrop → RandomHorizontalFlip → ColorJitter → ToTensor → Normalize.
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=img_size,
            scale=(0.08, 1.0),
            ratio=(0.75, 1.3333),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def get_val_transform(img_size=384):
    """Deterministic resize + normalize used for validation and inference."""
    return transforms.Compose([
        transforms.Resize(
            (img_size, img_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def get_val_transform_center_crop(resize_to=438, crop_size=384):
    """Val transform with Resize → CenterCrop → Normalize.

    Used in Augmentation code.ipynb as the evaluation transform.
    """
    return transforms.Compose([
        transforms.Resize(resize_to, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size=(crop_size, crop_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def get_trivial_augment_transform(img_size=384):
    """TrivialAugmentWide pipeline from Augmentation code.ipynb."""
    return transforms.Compose([
        transforms.Resize(
            (img_size, img_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.TrivialAugmentWide(
            interpolation=transforms.InterpolationMode.BILINEAR
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def get_augmix_transform(img_size=384, config_str="augmix-m5-w3-d2"):
    """AugMix pipeline via TIMM from Augmentation code.ipynb.

    Parameters
    ----------
    img_size : int
    config_str : str
        TIMM augmix config string, e.g. ``"augmix-m5-w3-d2"``.
    """
    from timm.data.auto_augment import augment_and_mix_transform

    return transforms.Compose([
        transforms.Resize(
            (img_size, img_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        augment_and_mix_transform(config_str, {"mean": _IMAGENET_MEAN}),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def get_randaugment_transform(
    img_size=384,
    num_ops=2,
    magnitude=9,
    brightness=0.4,
    contrast=0.4,
    saturation=0.4,
    hue=0.1,
    grayscale_p=0.1,
):
    """RandAugment + ColorJitter + RandomGrayscale pipeline.

    From Augmentation code.ipynb (``train_transform_timm``).
    """
    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=img_size,
            scale=(0.08, 1.0),
            ratio=(0.75, 1.3333),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandAugment(num_ops=num_ops, magnitude=magnitude),
        transforms.RandomApply(
            [transforms.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue,
            )],
            p=0.8,
        ),
        transforms.RandomGrayscale(p=grayscale_p),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


def get_timm_transforms(model):
    """Build train and val transforms from a TIMM model's resolved data config.

    Replaces the ``resolve_data_config`` + ``create_transform`` boilerplate
    used in timm_code.ipynb.

    Returns
    -------
    (train_transform, val_transform)
    """
    from timm.data import resolve_data_config, create_transform

    config = resolve_data_config({}, model=model)
    train_tf = create_transform(input_size=config["input_size"], is_training=True)
    val_tf   = create_transform(input_size=config["input_size"], is_training=False)
    return train_tf, val_tf


# ---------------------------------------------------------------------------
# Image cropping / preprocessing pipeline
# ---------------------------------------------------------------------------

def ensure_dir(path):
    """Create directory (and parents) if it does not exist."""
    os.makedirs(path, exist_ok=True)


def crop_to_square(img):
    """Center-crop a PIL image to a square using the shorter side.

    From Augmentation code.ipynb (``crop_to_square``).
    """
    w, h = img.size
    min_side = min(w, h)
    left   = (w - min_side) // 2
    top    = (h - min_side) // 2
    right  = left + min_side
    bottom = top  + min_side
    return img.crop((left, top, right, bottom))


def process_dataset(input_path, output_path, img_size=None):
    """Crop every image in an ImageFolder-style directory to a square and
    optionally resize it, saving the results to *output_path*.

    From Augmentation code.ipynb (``process_dataset``).

    Parameters
    ----------
    input_path : str
        Root directory with class sub-folders.
    output_path : str
        Destination root (class sub-folders are created automatically).
    img_size : int or None
        If provided, resize the square crop to ``(img_size, img_size)`` after
        cropping.
    """
    ensure_dir(output_path)
    dataset = ImageFolder(input_path)

    for class_name in dataset.classes:
        ensure_dir(os.path.join(output_path, class_name))

    for img_path, label in tqdm(dataset.samples, desc="Processing dataset"):
        class_name = dataset.classes[label]
        filename   = os.path.basename(img_path)
        out_path   = os.path.join(output_path, class_name, filename)

        try:
            with Image.open(img_path).convert("RGB") as img:
                img = crop_to_square(img)
                if img_size is not None:
                    img = img.resize((img_size, img_size), Image.BILINEAR)
                img.save(out_path)
        except Exception as e:
            print(f"[SKIP] {img_path}: {e}")


# ---------------------------------------------------------------------------
# Image / folder cleaning
# ---------------------------------------------------------------------------

_VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")


def is_image_file(filename):
    """Return True if *filename* has a recognised image extension."""
    return filename.lower().endswith(_VALID_EXTENSIONS)


def is_image_valid(image_path):
    """Return True if PIL can open and verify the image without error."""
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except Exception:
        return False


def clean_folder(directory):
    """Delete non-image files from all class sub-folders under *directory*.

    From Cleaning_duplicates_code.ipynb.
    """
    for subfolder in os.listdir(directory):
        folder_path = os.path.join(directory, subfolder)
        if not os.path.isdir(folder_path):
            continue
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            if not is_image_file(filename):
                print(f"Deleting non-image file: {file_path}")
                try:
                    os.remove(file_path)
                except Exception as e:
                    print(f"Failed to delete {file_path}: {e}")


def delete_corrupted_images(folder):
    """Walk *folder* recursively and delete images that PIL cannot fully load.

    From Cleaning_duplicates_code.ipynb.
    """
    deleted = checked = 0
    for root, _, files in os.walk(folder):
        for filename in files:
            if not is_image_file(filename):
                continue
            file_path = os.path.join(root, filename)
            checked += 1
            try:
                with Image.open(file_path) as img:
                    img.load()
            except Exception as e:
                print(f"[DELETING] {file_path} | {e}")
                try:
                    os.remove(file_path)
                    deleted += 1
                except Exception as de:
                    print(f"  [ERROR] Could not delete: {de}")
    print(f"Checked {checked} images, deleted {deleted} corrupted.")


# ---------------------------------------------------------------------------
# Feature analysis utilities
# ---------------------------------------------------------------------------

def count_sizes_aggregated(dataset):
    """Return a ``{class_name: count}`` dict for any ImageFolder-style dataset.

    Parameters
    ----------
    dataset : ImageFolder
        Must have ``.classes`` and ``.targets`` attributes.

    Returns
    -------
    dict[str, int]
    """
    from collections import Counter
    counts = Counter(dataset.targets)
    return {dataset.classes[k]: v for k, v in sorted(counts.items())}


def extract_features(model, loader, device):
    """Extract backbone features from a model for all samples in *loader*.

    Uses ``model.forward_features()`` when available (TIMM models), then
    applies global-average-pooling if the output is spatial.  Falls back
    to a forward-hook on the penultimate module for other model types.

    Parameters
    ----------
    model : nn.Module
        Must be in eval mode before calling.
    loader : DataLoader
    device : torch.device

    Returns
    -------
    features : np.ndarray, shape (N, D)
    labels   : np.ndarray, shape (N,)
    """
    import torch.nn.functional as F

    model.eval()
    all_feats, all_labels = [], []

    use_forward_features = hasattr(model, "forward_features")

    if not use_forward_features:
        # Hook on the layer before the final classifier
        feats_hook = []
        modules = list(model.children())
        hook_layer = modules[-2] if len(modules) >= 2 else modules[-1]

        def _hook(_, __, output):
            feats_hook.append(output.detach().cpu())

        handle = hook_layer.register_forward_hook(_hook)

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            if use_forward_features:
                out = model.forward_features(inputs)
                # spatial output → global average pool
                if out.dim() == 4:
                    out = F.adaptive_avg_pool2d(out, 1).flatten(1)
                elif out.dim() == 3:          # ViT: (B, tokens, D)
                    out = out[:, 0]           # CLS token
                all_feats.append(out.cpu().numpy())
            else:
                model(inputs)                 # triggers hook
                all_feats.append(feats_hook.pop().numpy())

            all_labels.extend(labels.numpy())

    if not use_forward_features:
        handle.remove()

    return np.vstack(all_feats), np.array(all_labels)


def compute_ks_shift(train_feats, test_feats, top_k=5):
    """Per-dimension Kolmogorov-Smirnov test between train and test features.

    Identifies feature dimensions with the largest distributional gap, which
    indicates domain/distribution shift between the two splits.

    Parameters
    ----------
    train_feats : np.ndarray, shape (N_train, D)
    test_feats  : np.ndarray, shape (N_test,  D)
    top_k : int
        Number of highest-drift dimensions to return.

    Returns
    -------
    mean_ks : float
        Mean KS statistic across all dimensions.
    top_dims : list[tuple[int, float]]
        ``[(dim_index, ks_stat), ...]`` for the *top_k* most-drifted dims.
    """
    from scipy.stats import ks_2samp

    n_dims = train_feats.shape[1]
    ks_stats = np.array([
        ks_2samp(train_feats[:, d], test_feats[:, d]).statistic
        for d in range(n_dims)
    ])
    sorted_idx = np.argsort(ks_stats)[::-1]
    top_dims = [(int(i), float(ks_stats[i])) for i in sorted_idx[:top_k]]
    return float(ks_stats.mean()), top_dims


def normalize_class_folders(root_dir, manual_renames=None):
    """Apply NFKC Unicode normalisation + strip invisible characters to all
    class sub-folder names.  Optionally apply manual typo corrections.

    From the folder-cleanup cell in organs_evaluation.ipynb.

    Parameters
    ----------
    root_dir : str
        Path that contains one sub-folder per class.
    manual_renames : dict, optional
        E.g. ``{"Prunus usrina": "Prunus ursina"}``.
    """
    if manual_renames is None:
        manual_renames = {}

    renamed = 0
    for name in os.listdir(root_dir):
        path = os.path.join(root_dir, name)
        if not os.path.isdir(path):
            continue
        cleaned = unicodedata.normalize("NFKC", name)
        cleaned = cleaned.replace("\u200b", "").replace("\ufeff", "").strip()
        cleaned = manual_renames.get(cleaned, cleaned)
        if cleaned != name:
            new_path = os.path.join(root_dir, cleaned)
            if not os.path.exists(new_path):
                os.rename(path, new_path)
                print(f"  Renamed: {name!r} -> {cleaned!r}")
                renamed += 1
            else:
                print(f"  Cannot rename {name!r}: target already exists.")
    print(
        f"{renamed} folder(s) renamed." if renamed else "No folder issues found."
    )
