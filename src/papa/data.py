"""Datos: descarga, conteo y (issue #3) índice, deduplicación y particiones.

Uso: `python -m papa.data download` descarga y cuenta las imágenes.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from papa import config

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


def _count(folder: Path) -> int:
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in config.IMG_EXTS)


def count_images() -> pd.DataFrame:
    """Imágenes por fuente, carpeta original y clase interna."""
    rows = []
    for variant in ("color", "segmented"):
        for folder, label in config.PV_FOLDERS.items():
            path = config.PV_DIR / "raw" / variant / folder
            rows.append({"fuente": f"pv_{variant}", "carpeta": folder, "clase": label, "n": _count(path)})
    for split in ("train", "test"):
        for folder, label in config.PD_FOLDERS.items():
            path = config.PD_DIR / split / folder
            rows.append({"fuente": f"pd_{split}", "carpeta": folder, "clase": label, "n": _count(path)})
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


if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        print(download_all().to_string(index=False))
    else:
        sys.exit("Uso: python -m papa.data download")
