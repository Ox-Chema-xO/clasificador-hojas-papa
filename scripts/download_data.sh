#!/usr/bin/env bash
# Descarga las imágenes de papa de PlantVillage y PlantDoc. Idempotente.
# Destino: data/ (o la ruta de la variable PAPA_DATA).
set -euo pipefail
cd "$(dirname "$0")/.."
python -m papa.data download
