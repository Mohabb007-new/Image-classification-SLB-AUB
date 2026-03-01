# SLB Plant Species Classification

Fine-grained classification of **102 Lebanese plant species** from organ-specific images (flower, leaf, fruit, stem, group). Built on ConvNeXtV2-Tiny with taxonomy-aware evaluation and multiple augmentation strategies.

## Repository Structure

```
slbproject-cropped-data/
├── data_utils.py              # Datasets, transforms, augmentation, feature analysis
├── training_utils.py          # Model creation, training loop, MLflow integration
├── taxonomy_utils.py          # Taxonomy dicts, genus/family evaluation, I/O helpers
│
├── Training.ipynb             # Main training pipeline (ConvNeXtV2-Tiny)
├── hyperparameter_tuning.ipynb
├── PEFT_tuning.ipynb          # LoRA/PEFT fine-tuning (ViT-Small-384)
├── evaluation_analysis.ipynb  # Full eval: GradCAM, taxonomy breakdown, confusion analysis
├── organs_evaluation.ipynb    # Cross-organ performance (Flower/Leaf/Fruit/Stem/Group)
├── Gbif-plantnet-data.ipynb   # External data (GBIF + PlantNet-300K) exploration
│
├── Advanced-augmentations/
│   ├── Augmentation_supermix.ipynb   # Training with SuperMix
│   ├── Augmentation_Gridmask.ipynb   # Training with GridMask
│   ├── supermix.py
│   └── Gridmask.py
│
└── PlantNet-300K-main/        # PlantNet-300K external library
```

## Key Components

### Utils
| Module | Responsibility |
|---|---|
| `data_utils.py` | `TensorFolderDataset`, `make_loaders`, transforms (`get_train_transform`, `get_val_transform`, `get_randaugment_transform`, `get_augmix_transform`), `extract_features`, `normalize_class_folders` |
| `training_utils.py` | `build_timm_model`, `freeze_backbone`, `run_training_loop` (MLflow), `run_inference`, `print_metrics` |
| `taxonomy_utils.py` | `SPECIES_TAXONOMY` (102 species → genus/family), `analyze_taxonomic_error_distribution`, `taxon_confusion_analysis`, `save_organ_results` / `load_organ_results` |

### Models
- **ConvNeXtV2-Tiny** (`timm/convnextv2_tiny.fcmae_ft_in22k_in1k_384`) — primary model
- **ViT-Small-384** — PEFT/LoRA fine-tuning experiments

### Augmentation Strategies
- RandAugment + MixUp/CutMix (baseline)
- TrivialAugment, AugMix
- GridMask
- SuperMix (soft-label mixing with KL divergence loss)

### Experiment Tracking
MLflow via DagShub (`Mohabb007-new/slbproject`).

## Evaluation

`evaluation_analysis.ipynb` covers:
- GradCAM visualizations on misclassified samples
- Per-class accuracy and macro metrics
- Taxonomy-aware error breakdown (same genus / same family / completely wrong)
- Top confused class pairs
- MixUp/CutMix augmented sample visualization

`organs_evaluation.ipynb` covers:
- Per-organ inference with a shared label mapping
- Family-level recall comparison across organs
- Combined recall heatmap

## Dependencies

```
torch torchvision timm
mlflow dagshub
torchcam           # GradCAM
timm[data]         # AugMix / RandAugment
numpy pandas matplotlib seaborn scikit-learn
```
