"""Datos: descarga, índice, deduplicación, particiones sin fuga y carga (docs/SPEC.md §1).

Uso:
    python -m papa.data            # descarga + índice + splits.csv + figuras 01–02
    python -m papa.data download   # solo descarga
"""

import json
import subprocess
import sys
from pathlib import Path

import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from papa import config

# =============================================================================
# Descarga (issue #2)
# =============================================================================

# Solo se baja lo necesario de cada repo (sparse checkout, patrones estilo .gitignore).
PV_PATTERNS = [
    *[f"/raw/color/{f}/" for f in config.PV_FOLDERS],
    *[f"/raw/segmented/{f}/" for f in config.PV_FOLDERS],          # E6 (sin fondo)
    *[f"/leaf_grouping/filtered_leafmaps/{f}.csv" for f in config.PV_FOLDERS],  # foto → hoja
    "/README_HF.md",                                               # declara la licencia
]
PD_PATTERNS = [
    *[f"/{split}/{f}/" for split in ("train", "test") for f in config.PD_FOLDERS],
    "/LICENSE.txt",
]


def _git(*args: str) -> str:
    out = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return out.stdout.strip()


def _sparse_clone(url: str, dest: Path, patterns: list[str]) -> str:
    """Clona solo `patterns` de `url` en `dest` y devuelve el commit descargado.

    Idempotente: si `dest` ya es un clon, solo reaplica los patrones (no descarga
    de nuevo lo que ya está).
    """
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        # --filter=blob:none: no baja ningún archivo hasta que el checkout lo pida.
        _git("clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest))
    _git("-C", str(dest), "sparse-checkout", "set", "--no-cone", *patterns)
    return _git("-C", str(dest), "rev-parse", "HEAD")


def _images(folder: Path) -> list[Path]:
    """Imágenes de una carpeta, en orden fijo (el orden afecta la partición)."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in config.IMG_EXTS)


def count_images() -> pd.DataFrame:
    """Imágenes por fuente, carpeta original y clase interna."""
    rows = []
    for variant in ("color", "segmented"):
        for folder, label in config.PV_FOLDERS.items():
            n = len(_images(config.PV_DIR / "raw" / variant / folder))
            rows.append({"fuente": f"pv_{variant}", "carpeta": folder, "clase": label, "n": n})
    for split in ("train", "test"):
        for folder, label in config.PD_FOLDERS.items():
            n = len(_images(config.PD_DIR / split / folder))
            rows.append({"fuente": f"pd_{split}", "carpeta": folder, "clase": label, "n": n})
    return pd.DataFrame(rows)


def download_all() -> pd.DataFrame:
    """Descarga PlantVillage y PlantDoc (solo papa) y registra commit y conteos.

    `results/data_sources.json` guarda el commit exacto de cada repo: así se
    sabe con qué versión de los datos se obtuvieron los resultados.
    """
    commits = {
        "plantvillage": _sparse_clone(config.PV_REPO, config.PV_DIR, PV_PATTERNS),
        "plantdoc": _sparse_clone(config.PD_REPO, config.PD_DIR, PD_PATTERNS),
    }
    counts = count_images()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sources = {
        "plantvillage": {"repo": config.PV_REPO, "commit": commits["plantvillage"], "licencia": "CC BY-SA 3.0"},
        "plantdoc": {"repo": config.PD_REPO, "commit": commits["plantdoc"], "licencia": "CC BY 4.0"},
        "conteos": counts.to_dict(orient="records"),
    }
    config.DATA_SOURCES_JSON.write_text(json.dumps(sources, indent=2, ensure_ascii=False))
    return counts


# =============================================================================
# Índice y hashes perceptuales (issue #3)
# =============================================================================

# Las 8 rotaciones y volteos de un cuadrado. Las 4 fotos de una hoja pueden
# estar giradas entre sí, y el pHash por sí solo no es invariante a eso.
_DIHEDRAL = [None, *(getattr(Image.Transpose, t) for t in (
    "ROTATE_90", "ROTATE_180", "ROTATE_270", "FLIP_LEFT_RIGHT",
    "FLIP_TOP_BOTTOM", "TRANSPOSE", "TRANSVERSE"))]


def _open_rgb(path: Path, size: int) -> Image.Image:
    img = Image.open(path)
    # En JPEG decodifica directamente a una escala cercana a `size`: mucho más
    # rápido con las fotos grandes de PlantDoc (hasta 3071×2016).
    img.draft("RGB", (size, size))
    return img.convert("RGB")


def _phash8(path: Path) -> list[str]:
    """pHash (64 bits, hex) de la imagen y de sus 7 rotaciones/volteos."""
    img = _open_rgb(path, 64)
    return [str(imagehash.phash(img if t is None else img.transpose(t))) for t in _DIHEDRAL]


def _hash_matrix(df: pd.DataFrame) -> np.ndarray:
    """Columna `phash8` (8 hex separados por '-') → matriz uint64 [N, 8]."""
    return np.array([[int(h, 16) for h in s.split("-")] for s in df["phash8"]], dtype=np.uint64)


def _near_pairs(h8_a: np.ndarray, h_b: np.ndarray, same: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Pares (i, j) cuya distancia de Hamming mínima es ≤ PHASH_MAX_DIST.

    Compara las 8 transformaciones de cada imagen i de A con el hash original
    de cada imagen j de B; con `same=True`, A y B son el mismo conjunto y se
    ignora cada imagen consigo misma.
    """
    best = np.full((len(h8_a), len(h_b)), 64, dtype=np.uint8)
    for t in range(h8_a.shape[1]):
        np.minimum(best, np.bitwise_count(h8_a[:, t, None] ^ h_b[None, :]), out=best)
    if same:
        np.fill_diagonal(best, 64)
    return np.nonzero(best <= config.PHASH_MAX_DIST)


def build_index() -> pd.DataFrame:
    """Una fila por imagen: ruta relativa a DATA_DIR, etiqueta, fuente, hoja y pHash.

    Las rutas son relativas para que `splits.csv` sirva igual en local y en Colab.
    """
    rows = []
    for folder, label in config.PV_FOLDERS.items():
        leaf_map = pd.read_csv(config.PV_DIR / "leaf_grouping" / "filtered_leafmaps" / f"{folder}.csv")
        leaf_of = dict(zip(leaf_map["File Name"], leaf_map["Leaf #"]))
        for p in _images(config.PV_DIR / "raw" / "color" / folder):
            original_name = p.name.split("___", 1)[1]   # "<uuid>___RS_HL 1864.JPG"
            rows.append({"path": p, "label_name": label, "source": "pv",
                         "leaf_id": f"{label}:{int(leaf_of[original_name])}"})
    for split in ("train", "test"):
        for folder, label in config.PD_FOLDERS.items():
            for p in _images(config.PD_DIR / split / folder):
                rows.append({"path": p, "label_name": label, "source": "pd", "leaf_id": None})

    df = pd.DataFrame(rows)
    df["label"] = df["label_name"].map(config.CLASS_TO_IDX)
    df["phash8"] = ["-".join(_phash8(p)) for p in df["path"]]
    df["phash"] = df["phash8"].str.split("-").str[0]
    df["path"] = [str(p.relative_to(config.DATA_DIR)) for p in df["path"]]
    return df


# =============================================================================
# Particiones (issue #3)
# =============================================================================

def _assign_splits(groups: pd.Series, labels: pd.Series, rng: np.random.Generator) -> dict:
    """Reparte grupos (hojas) en train/val/test por clase, según SPLIT_FRACTIONS."""
    group_label = labels.groupby(groups).first()   # una hoja tiene una sola clase
    fr = config.SPLIT_FRACTIONS
    assignment = {}
    for label in sorted(group_label.unique()):
        ids = np.sort(group_label.index[group_label == label].to_numpy())
        rng.shuffle(ids)
        n_train, n_val = round(fr["train"] * len(ids)), round(fr["val"] * len(ids))
        for k, g in enumerate(ids):
            assignment[g] = "train" if k < n_train else "val" if k < n_train + n_val else "test"
    return assignment


def _clean_plantdoc(pdoc: pd.DataFrame, h_pd: np.ndarray, h_pv: np.ndarray) -> tuple[pd.DataFrame, dict]:
    """Quita de PlantDoc las fotos que están en PV y resuelve sus duplicados internos.

    PlantDoc se armó con fotos de internet y repite algunas, a veces con
    etiquetas opuestas (la misma foto como tizón temprano y como tardío). Si las
    copias coinciden en la etiqueta se conserva una; si no, se descartan todas,
    porque no se sabe cuál es la verdadera.
    """
    in_pv = set(_near_pairs(h_pd, h_pv[:, 0])[0])

    i, j = _near_pairs(h_pd, h_pd[:, 0], same=True)
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(pdoc), len(pdoc)))
    _, component = connected_components(graph, directed=False)
    drop_dup, drop_conflict = set(), set()
    for comp in np.unique(component):
        members = np.flatnonzero(component == comp)
        if len(members) == 1:
            continue
        if pdoc.loc[members, "label"].nunique() > 1:
            drop_conflict.update(members)
        else:
            drop_dup.update(members[1:])

    drop = sorted(in_pv | drop_dup | drop_conflict)
    report = {
        "pd_fotos": len(pdoc),
        "pd_excluidas_por_estar_en_pv": len(in_pv),
        "pd_excluidas_por_duplicado_misma_etiqueta": len(drop_dup - in_pv),
        "pd_excluidas_por_etiquetas_en_conflicto": len(drop_conflict - in_pv),
        "pd_rutas_en_conflicto": sorted(pdoc.loc[sorted(drop_conflict), "path"]),
    }
    return pdoc.drop(index=drop).reset_index(drop=True), report


def make_splits(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Particiona PV por hoja física, depura PD y escribe `results/splits.csv`.

    Devuelve (splits, reporte). El reporte cuantifica cada decisión de limpieza
    para poder citarla en el informe.
    """
    pv = df[df["source"] == "pv"].reset_index(drop=True)
    pdoc = df[df["source"] == "pd"].reset_index(drop=True)
    h_pv, h_pd = _hash_matrix(pv), _hash_matrix(pdoc)

    # 1) Grupo = hoja física según el mapa oficial (4 fotos por hoja).
    pv["group"] = pv["leaf_id"].astype("category").cat.codes

    # Diagnóstico: ¿podría el pHash reemplazar al mapa de hojas? Se cuenta
    # cuántos pares de la misma hoja detecta y cuántos pares une entre hojas
    # distintas (inspeccionados a mano: son hojas diferentes, falsos positivos).
    i, j = _near_pairs(h_pv, h_pv[:, 0], same=True)
    pairs = {(min(a, b), max(a, b)) for a, b in zip(i, j)}
    same_leaf = sum(pv["group"][a] == pv["group"][b] for a, b in pairs)
    same_leaf_total = int(sum(k * (k - 1) // 2 for k in pv["group"].value_counts()))

    # 2) Partición por hojas, estratificada por clase.
    assignment = _assign_splits(pv["group"], pv["label"], np.random.default_rng(config.SPLIT_SEED))
    pv["split"] = pv["group"].map(assignment)

    # 3) PlantDoc (solo prueba en campo), depurado.
    pdoc, pd_report = _clean_plantdoc(pdoc, h_pd, h_pv)
    pdoc["group"] = pv["group"].max() + 1 + np.arange(len(pdoc))
    pdoc["split"] = "field"

    splits = pd.concat([pv, pdoc], ignore_index=True)
    splits = splits[["path", "label", "label_name", "source", "leaf_id", "group", "split"]]

    # Garantía anti-fuga: ninguna hoja aparece en dos particiones.
    assert splits.groupby("group")["split"].nunique().max() == 1, "una hoja cruza particiones"
    assert not splits["path"].duplicated().any()

    report = {
        "pv_fotos": len(pv),
        "pv_hojas": int(pv["group"].nunique()),
        "phash_pares_misma_hoja_detectados": f"{same_leaf}/{same_leaf_total}",
        "phash_pares_entre_hojas_distintas": len(pairs) - same_leaf,
        **pd_report,
        "pd_fotos_finales": len(pdoc),
        "fotos_por_particion": splits.groupby(["split", "label_name"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "hojas_por_particion": pv.groupby(["split", "label_name"])["group"].nunique().unstack(fill_value=0).to_dict(orient="index"),
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits.to_csv(config.SPLITS_CSV, index=False)
    (config.RESULTS_DIR / "data_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=int))
    return splits, report


def load_splits() -> pd.DataFrame:
    """Lee la partición fija. Es la única fuente de particiones del proyecto."""
    return pd.read_csv(config.SPLITS_CSV)


def to_segmented(df: pd.DataFrame) -> pd.DataFrame:
    """Misma partición, pero con la versión sin fondo de cada foto de PV (E6).

    raw/color/<clase>/<x>.JPG → raw/segmented/<clase>/<x>_final_masked.jpg
    """
    df = df.copy()
    df["path"] = [str(Path(p.replace("/raw/color/", "/raw/segmented/", 1)).with_suffix("")) + "_final_masked.jpg"
                  for p in df["path"]]
    return df


def load_arrays(df: pd.DataFrame, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Imágenes de `df` como uint8 [N, size, size, 3] y etiquetas int64 [N].

    Se redimensiona la foto completa a un cuadrado (sin recortar): en PlantDoc
    eso deforma un poco las fotos no cuadradas, pero no se pierde ninguna hoja.
    """
    X = np.empty((len(df), size, size, 3), dtype=np.uint8)
    for k, rel in enumerate(df["path"]):
        img = _open_rgb(config.DATA_DIR / rel, size)
        X[k] = np.asarray(img.resize((size, size), Image.Resampling.BILINEAR))
    return X, df["label"].to_numpy(dtype=np.int64)


# =============================================================================
# Figuras 01–02 (issue #3)
# =============================================================================

_SPLIT_NAMES = {"train": "Entrenamiento", "val": "Validación", "test": "Prueba", "field": "Campo (PlantDoc)"}
_TEXT, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(_MUTED)
    ax.tick_params(colors=_MUTED, length=0)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_class_distribution(splits: pd.DataFrame) -> plt.Figure:
    """Figura 01: fotos por partición y clase (con hojas físicas en el eje)."""
    order = ["train", "val", "test", "field"]
    counts = splits.groupby(["split", "label_name"]).size().unstack(fill_value=0).reindex(order)
    leaves = splits.dropna(subset=["leaf_id"]).groupby("split")["leaf_id"].nunique()

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    width = 0.26
    for k, cls in enumerate(config.CLASSES):
        x = np.arange(len(order)) + (k - 1) * width
        values = counts.get(cls, pd.Series(0, index=order)).to_numpy()
        bars = ax.bar(x, values, width=width - 0.03, color=config.CLASS_COLORS[cls],
                      label=config.CLASS_NAMES_ES[cls])
        for bar, v in zip(bars, values):
            if v:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 8, str(v),
                        ha="center", va="bottom", fontsize=8, color=_TEXT)
    ax.set_xticks(np.arange(len(order)), [
        f"{_SPLIT_NAMES[s]}\n({leaves[s]} hojas)" if s in leaves else f"{_SPLIT_NAMES[s]}\n(fotos de internet)"
        for s in order], fontsize=9, color=_TEXT)
    ax.set_ylabel("Fotos", color=_MUTED)
    ax.set_title("Fotos por partición y clase", loc="left", color=_TEXT, fontsize=12)
    _style(ax)
    ax.legend(frameon=False, ncols=3, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "01_clases.png", bbox_inches="tight")
    return fig


def plot_examples(splits: pd.DataFrame, per_side: int = 4) -> plt.Figure:
    """Figura 02: ejemplos por clase, laboratorio (izq.) frente a campo (der.)."""
    rng = np.random.default_rng(config.SPLIT_SEED)
    fig, axes = plt.subplots(len(config.CLASSES), 2 * per_side,
                             figsize=(2 * per_side * 1.35, len(config.CLASSES) * 1.5), dpi=150)
    for r, cls in enumerate(config.CLASSES):
        lab = splits[(splits["split"] == "train") & (splits["label_name"] == cls)].drop_duplicates("leaf_id")
        field = splits[(splits["split"] == "field") & (splits["label_name"] == cls)]
        samples = [lab.sample(min(per_side, len(lab)), random_state=rng.integers(1e9)),
                   field.sample(min(per_side, len(field)), random_state=rng.integers(1e9))]
        for side, sample in enumerate(samples):
            for c in range(per_side):
                ax = axes[r, side * per_side + c]
                ax.set_xticks([]); ax.set_yticks([])
                ax.spines[:].set_visible(False)
                if c < len(sample):
                    X, _ = load_arrays(sample.iloc[[c]], 128)
                    ax.imshow(X[0])
                elif c == 0:
                    ax.text(0, 0.5, "PlantDoc no tiene\nhojas sanas", fontsize=8, color=_MUTED,
                            va="center", transform=ax.transAxes)
        axes[r, 0].set_ylabel(config.CLASS_NAMES_ES[cls], color=_TEXT, fontsize=9, rotation=0, ha="right", va="center")
    axes[0, 0].set_title("Laboratorio (PlantVillage)", loc="left", fontsize=10, color=_TEXT)
    axes[0, per_side].set_title("Campo (PlantDoc)", loc="left", fontsize=10, color=_TEXT)
    fig.tight_layout(w_pad=0.3, h_pad=0.3)
    fig.savefig(config.FIG_DIR / "02_ejemplos.png", bbox_inches="tight")
    return fig


if __name__ == "__main__":
    args = sys.argv[1:]
    if args not in ([], ["download"]):
        sys.exit("Uso: python -m papa.data [download]")
    print(download_all().to_string(index=False))
    if not args:
        index = build_index()
        splits, report = make_splits(index)
        config.FIG_DIR.mkdir(parents=True, exist_ok=True)
        plot_class_distribution(splits)
        plot_examples(splits)
        print(json.dumps(report, indent=2, ensure_ascii=False, default=int))
