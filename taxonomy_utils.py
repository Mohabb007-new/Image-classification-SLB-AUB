"""
taxonomy_utils.py
=================
Taxonomy-aware evaluation, cross-dataset label mapping, organ recall
comparison, and confusion analysis utilities.

Extracted from:
  - organs_evaluation.ipynb (taxon confusion functions, cross-organ heatmap)
  - Organs_classification_reports.ipynb (combine_recalls, find_largest_recall_diff)
  - inat-test.ipynb (build_label_mapping)
"""

import os
import pickle
import numpy as np
from collections import Counter, defaultdict
from itertools import combinations
from sklearn.metrics import confusion_matrix, classification_report


# ---------------------------------------------------------------------------
# Dataset taxonomy — 102 SLB plant species
# ---------------------------------------------------------------------------

#: Shared taxonomy dict used across all evaluation notebooks.
#: Format: ``{species_name: {"genus": str, "family": str}}``
SPECIES_TAXONOMY = {
    "Acantholimon libanoticum":  {"genus": "Acantholimon",  "family": "Plumbaginaceae"},
    "Acer tauricolum":           {"genus": "Acer",          "family": "Sapindaceae"},
    "Ajuga chamaepitys":         {"genus": "Ajuga",         "family": "Lamiaceae"},
    "Alcea kurdica":             {"genus": "Alcea",         "family": "Malvaceae"},
    "Alkanna orientalis":        {"genus": "Alkanna",       "family": "Boraginaceae"},
    "Allium ampeloprasum":       {"genus": "Allium",        "family": "Amaryllidaceae"},
    "Allium rotundum":           {"genus": "Allium",        "family": "Amaryllidaceae"},
    "Allium truncatum":          {"genus": "Allium",        "family": "Amaryllidaceae"},
    "Alyssum dasycarpum":        {"genus": "Alyssum",       "family": "Brassicaceae"},
    "Anchusa azurea":            {"genus": "Anchusa",       "family": "Boraginaceae"},
    "Anemone blanda":            {"genus": "Anemone",       "family": "Ranunculaceae"},
    "Anthemis tinctoria":        {"genus": "Anthemis",      "family": "Asteraceae"},
    "Anthriscus nemorosa":       {"genus": "Anthriscus",    "family": "Apiaceae"},
    "Arabis caucasica":          {"genus": "Arabis",        "family": "Brassicaceae"},
    "Arctium minus":             {"genus": "Arctium",       "family": "Asteraceae"},
    "Astragalus aduncus":        {"genus": "Astragalus",    "family": "Fabaceae"},
    "Astragalus drusorum":       {"genus": "Astragalus",    "family": "Fabaceae"},
    "Astragalus hamosus":        {"genus": "Astragalus",    "family": "Fabaceae"},
    "Astragalus psoraloides":    {"genus": "Astragalus",    "family": "Fabaceae"},
    "Bellevalia flexuosa":       {"genus": "Bellevalia",    "family": "Asparagaceae"},
    "Bellevalia kurdistanica":   {"genus": "Bellevalia",    "family": "Asparagaceae"},
    "Bellevalia longipes":       {"genus": "Bellevalia",    "family": "Asparagaceae"},
    "Bellevalia paradoxa":       {"genus": "Bellevalia",    "family": "Asparagaceae"},
    "Capsella bursa-pastoris":   {"genus": "Capsella",      "family": "Brassicaceae"},
    "Centaurea iberica":         {"genus": "Centaurea",     "family": "Asteraceae"},
    "Centaurea triumfettii":     {"genus": "Centaurea",     "family": "Asteraceae"},
    "Cerasus microcarpa":        {"genus": "Cerasus",       "family": "Rosaceae"},
    "Chaerophyllum macropodum":  {"genus": "Chaerophyllum", "family": "Apiaceae"},
    "Cichorium intybus":         {"genus": "Cichorium",     "family": "Asteraceae"},
    "Consolida orientalis":      {"genus": "Consolida",     "family": "Ranunculaceae"},
    "Convolvulus arvensis":      {"genus": "Convolvulus",   "family": "Convolvulaceae"},
    "Cota tinctoria":            {"genus": "Cota",          "family": "Asteraceae"},
    "Cousinia stridulosa":       {"genus": "Cousinia",      "family": "Asteraceae"},
    "Crataegus azarolus":        {"genus": "Crataegus",     "family": "Rosaceae"},
    "Crepis sancta":             {"genus": "Crepis",        "family": "Asteraceae"},
    "Cyclamen coum":             {"genus": "Cyclamen",      "family": "Primulaceae"},
    "Cynara syriaca":            {"genus": "Cynara",        "family": "Asteraceae"},
    "Daucus carota":             {"genus": "Daucus",        "family": "Apiaceae"},
    "Digitalis ferruginea":      {"genus": "Digitalis",     "family": "Plantaginaceae"},
    "Echinops ritro":            {"genus": "Echinops",      "family": "Asteraceae"},
    "Erodium cicutarium":        {"genus": "Erodium",       "family": "Geraniaceae"},
    "Eryngium billardierei":     {"genus": "Eryngium",      "family": "Apiaceae"},
    "Eryngium creticum":         {"genus": "Eryngium",      "family": "Apiaceae"},
    "Euphorbia macroclada":      {"genus": "Euphorbia",     "family": "Euphorbiaceae"},
    "Ferulago angulata":         {"genus": "Ferulago",      "family": "Apiaceae"},
    "Gagea reticulata":          {"genus": "Gagea",         "family": "Liliaceae"},
    "Galium aparine":            {"genus": "Galium",        "family": "Rubiaceae"},
    "Geranium tuberosum":        {"genus": "Geranium",      "family": "Geraniaceae"},
    "Gundelia tournefortii":     {"genus": "Gundelia",      "family": "Asteraceae"},
    "Hedysarum varium":          {"genus": "Hedysarum",     "family": "Fabaceae"},
    "Hypericum scabrum":         {"genus": "Hypericum",     "family": "Hypericaceae"},
    "Inula viscosa":             {"genus": "Inula",         "family": "Asteraceae"},
    "Iris barnumiae":            {"genus": "Iris",          "family": "Iridaceae"},
    "Iris kirkwoodiae":          {"genus": "Iris",          "family": "Iridaceae"},
    "Iris meda":                 {"genus": "Iris",          "family": "Iridaceae"},
    "Lathyrus cicera":           {"genus": "Lathyrus",      "family": "Fabaceae"},
    "Linum mucronatum":          {"genus": "Linum",         "family": "Linaceae"},
    "Lotus gebelia":             {"genus": "Lotus",         "family": "Fabaceae"},
    "Lupinus pilosus":           {"genus": "Lupinus",       "family": "Fabaceae"},
    "Medicago rigidula":         {"genus": "Medicago",      "family": "Fabaceae"},
    "Mentha longifolia":         {"genus": "Mentha",        "family": "Lamiaceae"},
    "Micromeria myrtifolia":     {"genus": "Micromeria",    "family": "Lamiaceae"},
    "Muscari neglectum":         {"genus": "Muscari",       "family": "Asparagaceae"},
    "Noaea mucronata":           {"genus": "Noaea",         "family": "Amaranthaceae"},
    "Onosma alboroseum":         {"genus": "Onosma",        "family": "Boraginaceae"},
    "Onosma isaurica":           {"genus": "Onosma",        "family": "Boraginaceae"},
    "Onosma sericeum":           {"genus": "Onosma",        "family": "Boraginaceae"},
    "Ornithogalum oligophyllum": {"genus": "Ornithogalum",  "family": "Asparagaceae"},
    "Orobanche alba":            {"genus": "Orobanche",     "family": "Orobanchaceae"},
    "Paeonia mascula":           {"genus": "Paeonia",       "family": "Paeoniaceae"},
    "Papaver rhoeas":            {"genus": "Papaver",       "family": "Papaveraceae"},
    "Peganum harmala":           {"genus": "Peganum",       "family": "Nitrariaceae"},
    "Phlomis kurdica":           {"genus": "Phlomis",       "family": "Lamiaceae"},
    "Phlomis olivieri":          {"genus": "Phlomis",       "family": "Lamiaceae"},
    "Plantago lanceolata":       {"genus": "Plantago",      "family": "Plantaginaceae"},
    "Prangos ferulacea":         {"genus": "Prangos",       "family": "Apiaceae"},
    "Primula auriculata":        {"genus": "Primula",       "family": "Primulaceae"},
    "Prunus ursina":             {"genus": "Prunus",        "family": "Rosaceae"},
    "Ranunculus millefoliatus":  {"genus": "Ranunculus",    "family": "Ranunculaceae"},
    "Rosa canina":               {"genus": "Rosa",          "family": "Rosaceae"},
    "Rosa foetida":              {"genus": "Rosa",          "family": "Rosaceae"},
    "Rubus sanctus":             {"genus": "Rubus",         "family": "Rosaceae"},
    "Rumex acetosella":          {"genus": "Rumex",         "family": "Polygonaceae"},
    "Salvia multicaulis":        {"genus": "Salvia",        "family": "Lamiaceae"},
    "Salvia virgata":            {"genus": "Salvia",        "family": "Lamiaceae"},
    "Scabiosa rotata":           {"genus": "Scabiosa",      "family": "Caprifoliaceae"},
    "Scorzonera mollis":         {"genus": "Scorzonera",    "family": "Asteraceae"},
    "Securigera securidaca":     {"genus": "Securigera",    "family": "Fabaceae"},
    "Silene bolanthoides":       {"genus": "Silene",        "family": "Caryophyllaceae"},
    "Silene coniflora":          {"genus": "Silene",        "family": "Caryophyllaceae"},
    "Sinapis arvensis":          {"genus": "Sinapis",       "family": "Brassicaceae"},
    "Stachys lavandulifolia":    {"genus": "Stachys",       "family": "Lamiaceae"},
    "Teucrium polium":           {"genus": "Teucrium",      "family": "Lamiaceae"},
    "Thymus kotschyanus":        {"genus": "Thymus",        "family": "Lamiaceae"},
    "Tragopogon collinus":       {"genus": "Tragopogon",    "family": "Asteraceae"},
    "Trifolium campestre":       {"genus": "Trifolium",     "family": "Fabaceae"},
    "Trifolium pratense":        {"genus": "Trifolium",     "family": "Fabaceae"},
    "Tulipa systola":            {"genus": "Tulipa",        "family": "Liliaceae"},
    "Verbascum cheiranthifolium":{"genus": "Verbascum",     "family": "Scrophulariaceae"},
    "Verbascum phlomoides":      {"genus": "Verbascum",     "family": "Scrophulariaceae"},
    "Veronica multifida":        {"genus": "Veronica",      "family": "Plantaginaceae"},
    "Vicia tenuifolia":          {"genus": "Vicia",         "family": "Fabaceae"},
}


# ---------------------------------------------------------------------------
# Cross-dataset label mapping
# ---------------------------------------------------------------------------

def build_label_mapping(train_dataset, test_dataset):
    """Map train class indices to test class indices by matching folder names.

    Used in inat-test.ipynb and organs_evaluation.ipynb for cross-dataset
    evaluation where train and test sets may have different index orderings.

    Parameters
    ----------
    train_dataset : torchvision ImageFolder (or any dataset with .class_to_idx)
    test_dataset  : same

    Returns
    -------
    train_to_test : dict  {train_idx -> test_idx}
    test_to_train : dict  {test_idx -> train_idx}
    missing       : list  class names present in train but absent from test
    """
    train_idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}
    train_to_test, test_to_train, missing = {}, {}, []

    for train_idx, cls_name in train_idx_to_class.items():
        if cls_name in test_dataset.class_to_idx:
            test_idx = test_dataset.class_to_idx[cls_name]
            train_to_test[train_idx] = test_idx
            test_to_train[test_idx] = train_idx
        else:
            missing.append(cls_name)
            print(f"Warning: class '{cls_name}' not found in test set")

    return train_to_test, test_to_train, missing


# ---------------------------------------------------------------------------
# Taxonomy confusion analysis
# ---------------------------------------------------------------------------

def taxon_confusion_analysis(y_true, y_pred, class_names, taxonomy, level="family"):
    """Aggregate species-level predictions to family or genus level.

    From organs_evaluation.ipynb (``taxon_confusion_analysis``).

    Parameters
    ----------
    y_true, y_pred : array-like of int (species indices)
    class_names    : list of str  (index → species name)
    taxonomy       : dict  {species_name: {"genus": ..., "family": ...}}
    level          : "family" or "genus"

    Returns
    -------
    cm       : np.ndarray  confusion matrix at taxon level
    labels   : list of str  sorted taxon labels
    correct  : Counter  {taxon -> correct count}
    incorrect: Counter  {taxon -> incorrect count}
    """
    def _get(indices):
        return [taxonomy[class_names[i]][level] for i in indices]

    tt, pt = _get(y_true), _get(y_pred)
    labels = sorted(set(tt + pt))
    cm = confusion_matrix(tt, pt, labels=labels)
    correct   = Counter(t for t, p in zip(tt, pt) if t == p)
    incorrect = Counter(t for t, p in zip(tt, pt) if t != p)
    return cm, labels, correct, incorrect


def get_sorted_incorrect_pairs(cm, class_names, min_count=2):
    """All off-diagonal (true, pred, count) triples with count >= min_count,
    sorted descending by count.

    Works for both species-level and family/genus-level confusion matrices.
    From organs_evaluation.ipynb (``get_sorted_incorrect_family_pairs``).
    """
    return sorted(
        [
            (class_names[i], class_names[j], cm[i, j])
            for i in range(len(class_names))
            for j in range(len(class_names))
            if i != j and cm[i, j] >= min_count
        ],
        key=lambda x: x[2],
        reverse=True,
    )


def get_top_confused_classes(cm, class_names, top_n=20):
    """Return a reduced confusion matrix for the top-N most confused classes.

    Ranks by total off-diagonal confusion (row sum + col sum - diagonal).
    From organs_evaluation.ipynb (``get_top_confused_classes``).

    Returns
    -------
    (reduced_cm, reduced_class_names)
    """
    sums = cm.sum(axis=1) + cm.sum(axis=0) - np.diag(cm)
    idx = np.argsort(sums)[::-1][:top_n]
    return cm[np.ix_(idx, idx)], [class_names[i] for i in idx]


# ---------------------------------------------------------------------------
# Partial taxonomic match analysis
# ---------------------------------------------------------------------------

def analyze_partial_taxonomic_matches(y_true, y_pred, class_names, taxonomy):
    """Split errors into same-family and same-genus misclassifications.

    From organs_evaluation.ipynb (``analyze_partial_taxonomic_matches``).

    Returns
    -------
    same_family : list of (true_species, pred_species, family_name)
    same_genus  : list of (true_species, pred_species, genus_name)
    """
    same_fam, same_gen = [], []
    for ti, pi in zip(y_true, y_pred):
        ts, ps = class_names[ti], class_names[pi]
        if ts == ps:
            continue
        ti_info = taxonomy.get(ts)
        pi_info = taxonomy.get(ps)
        if not ti_info or not pi_info:
            continue
        if ti_info["family"] == pi_info["family"]:
            same_fam.append((ts, ps, ti_info["family"]))
        if ti_info["genus"] == pi_info["genus"]:
            same_gen.append((ts, ps, ti_info["genus"]))
    return same_fam, same_gen


def analyze_taxonomic_error_distribution(y_true, y_pred, class_names, taxonomy):
    """Summarise misclassifications by taxonomic proximity.

    From organs_evaluation.ipynb (``analyze_taxonomic_error_distribution``).

    Returns
    -------
    dict with keys:
        "total", "correct_family", "correct_genus", "completely_wrong"
    """
    total = cfam = cgen = wrong = 0
    for ti, pi in zip(y_true, y_pred):
        if class_names[ti] == class_names[pi]:
            continue
        total += 1
        ti_info = taxonomy.get(class_names[ti])
        pi_info = taxonomy.get(class_names[pi])
        if not ti_info or not pi_info:
            continue
        if ti_info["family"] == pi_info["family"]:
            cfam += 1
        elif ti_info["genus"] == pi_info["genus"]:
            cgen += 1
        else:
            wrong += 1
    return {
        "total": total,
        "correct_family": cfam,
        "correct_genus": cgen,
        "completely_wrong": wrong,
    }


# ---------------------------------------------------------------------------
# Cross-organ recall comparison
# ---------------------------------------------------------------------------

def combine_recalls(named_dicts):
    """Merge per-organ classification report dicts into a single dict.

    Parameters
    ----------
    named_dicts : dict  {organ_name: classification_report_dict}
        Where each report dict maps species names to their metric sub-dicts
        (as returned by sklearn's ``classification_report(..., output_dict=True)``).

    Returns
    -------
    combined : dict  {species: {organ: recall_value_or_None}}

    From Organs_classification_reports.ipynb (``combine_recalls``).
    """
    combined = {}
    for dict_name, d in named_dicts.items():
        for species, metrics in d.items():
            combined.setdefault(species, {})[dict_name] = metrics.get("recall")

    # Fill missing organs with None
    for species, recalls in combined.items():
        for name in named_dicts:
            recalls.setdefault(name, None)

    return combined


def find_largest_recall_diff(combined_dict):
    """For each species, find the organ pair with the largest recall difference.

    High difference = the model recognises the species well in one organ type
    but poorly in another.

    Parameters
    ----------
    combined_dict : dict  output of ``combine_recalls``

    Returns
    -------
    result : dict  {species: {"organs": "organ1-organ2", "diff": float, "recalls": dict}}
        Sorted descending by diff.

    From Organs_classification_reports.ipynb (``find_largest_recall_diff``).
    """
    result = {}
    for species, recalls in combined_dict.items():
        valid = {k: v for k, v in recalls.items() if v is not None}
        if len(valid) < 2:
            continue
        max_diff, max_pair = 0.0, None
        for (o1, v1), (o2, v2) in combinations(valid.items(), 2):
            diff = abs(v1 - v2)
            if diff > max_diff:
                max_diff, max_pair = diff, (o1, o2)
        if max_pair:
            result[species] = {
                "organs": f"{max_pair[0]}-{max_pair[1]}",
                "diff": round(max_diff, 2),
                "recalls": recalls,
            }
    return dict(sorted(result.items(), key=lambda x: x[1]["diff"], reverse=True))


# ---------------------------------------------------------------------------
# Visualization helpers (taxonomy level)
# ---------------------------------------------------------------------------

def plot_taxon_confusion_matrix(cm, labels, title):
    """Seaborn heatmap of a family- or genus-level confusion matrix.

    Parameters
    ----------
    cm     : np.ndarray  (N x N)
    labels : list of str  taxon labels (rows = true, cols = predicted)
    title  : str
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(max(10, len(labels) * 0.7), max(8, len(labels) * 0.65)))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


def plot_taxon_histogram(correct, incorrect, title):
    """Grouped bar chart: correct vs incorrect prediction counts per taxon.

    Parameters
    ----------
    correct   : Counter  {taxon -> correct count}
    incorrect : Counter  {taxon -> incorrect count}
    title     : str
    """
    import matplotlib.pyplot as plt

    taxa = sorted(set(correct) | set(incorrect))
    x, w = np.arange(len(taxa)), 0.35

    plt.figure(figsize=(max(12, len(taxa) * 0.5), 6))
    plt.bar(x - w / 2, [correct.get(t, 0)   for t in taxa], w, label="Correct",   color="green")
    plt.bar(x + w / 2, [incorrect.get(t, 0) for t in taxa], w, label="Incorrect", color="red")
    plt.xticks(x, taxa, rotation=45, ha="right")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Cross-organ family recall
# ---------------------------------------------------------------------------

def get_family_recalls(organ_entry, taxonomy):
    """Compute average recall per plant family for one organ's saved results.

    Parameters
    ----------
    organ_entry : dict
        One entry from the ``organ_data`` dict as saved by
        ``save_organ_results`` — must have keys
        ``"y_true"``, ``"y_pred"``, ``"class_names"``.
    taxonomy : dict
        ``{species_name: {"family": ..., "genus": ...}}``

    Returns
    -------
    dict  {family_name: mean_recall}
    """
    report = classification_report(
        organ_entry["y_true"],
        organ_entry["y_pred"],
        target_names=organ_entry["class_names"],
        zero_division=0,
        output_dict=True,
    )
    fam_vals = defaultdict(list)
    for s in organ_entry["class_names"]:
        if s in report and s in taxonomy:
            fam_vals[taxonomy[s]["family"]].append(report[s]["recall"])
    return {fam: float(np.mean(vals)) for fam, vals in fam_vals.items()}


# ---------------------------------------------------------------------------
# Organ result I/O
# ---------------------------------------------------------------------------

def save_organ_results(organ_type, y_true, y_pred, cm, class_names, pkl_path):
    """Serialize one organ's evaluation results to a pickle file.

    The saved dict contains the keys needed by Section 2 cross-organ
    comparison: ``organ_type``, ``y_true``, ``y_pred``,
    ``confusion_matrix``, ``class_names``, ``accuracy``.

    Parameters
    ----------
    organ_type  : str   e.g. ``"Flower"``
    y_true      : np.ndarray
    y_pred      : np.ndarray
    cm          : np.ndarray  confusion matrix
    class_names : list of str
    pkl_path    : str   destination file path (parent dir created if needed)
    """
    os.makedirs(os.path.dirname(os.path.abspath(pkl_path)), exist_ok=True)
    results = {
        "organ_type":       organ_type,
        "y_true":           y_true,
        "y_pred":           y_pred,
        "confusion_matrix": cm,
        "class_names":      class_names,
        "accuracy":         float((y_true == y_pred).mean() * 100),
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved {pkl_path}  |  accuracy: {results['accuracy']:.2f}%")


def load_organ_results(pkl_files_dict):
    """Load saved organ evaluation results from pickle files.

    Parameters
    ----------
    pkl_files_dict : dict  {organ_name: pkl_file_path}
        e.g. ``{"flower": "pkls/eval_results_Flower.pkl", ...}``

    Returns
    -------
    organ_data : dict  {organ_name: result_dict}
        Missing files are skipped with a printed warning.
    """
    organ_data = {}
    for organ, path in pkl_files_dict.items():
        try:
            with open(path, "rb") as f:
                organ_data[organ] = pickle.load(f)
            d = organ_data[organ]
            print(f"[{organ}]  {len(d['class_names'])} species  |  accuracy: {d['accuracy']:.2f}%")
        except FileNotFoundError:
            print(f"Missing: {path} — run Section 1 with organ_type='{organ.title()}' first")
    return organ_data


def compute_organ_recalls(organ_data):
    """Recompute per-species recall from saved organ evaluation results.

    Parameters
    ----------
    organ_data : dict  {organ_name: {"y_true", "y_pred", "class_names", ...}}
        As saved to pkl files by organs_evaluation.ipynb.

    Returns
    -------
    organ_recalls : dict  {organ_name: {species: recall}}
    """
    from sklearn.metrics import classification_report

    organ_recalls = {}
    for organ, data in organ_data.items():
        report = classification_report(
            data["y_true"],
            data["y_pred"],
            target_names=data["class_names"],
            zero_division=0,
            output_dict=True,
        )
        organ_recalls[organ] = {
            s: report[s]["recall"]
            for s in data["class_names"]
            if s in report
        }
    return organ_recalls
