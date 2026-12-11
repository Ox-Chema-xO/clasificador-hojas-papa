# CLAUDE.md — clasificador-hojas-papa

Clasificación de enfermedades en hojas de papa (tizón temprano, tizón tardío, sana). Se entrena con fotos de laboratorio (PlantVillage) y se mide la caída de rendimiento en fotos de campo (PlantDoc). Lo que importa es un **método honesto**, no la máxima exactitud.

Equipo de 2 personas (A y B), cada una con su propio Claude Code. Las tareas están en los **issues de GitHub** (`gh issue list --assignee @me`).

## Leer antes de trabajar
- `docs/SPEC.md`: datos, particiones, experimentos, métricas e **interfaces entre módulos** (§6). No cambies una firma de §6 sin anotarlo en el issue y en SPEC.
- El issue que estás resolviendo: `gh issue view <n>`.

## Stack
- Python 3.12 en local (`.python-version`); Colab usa 3.13 y está probado, TensorFlow/Keras 3, scikit-learn, numpy, pandas, Pillow, imagehash, matplotlib; jupytext para el notebook.
- Entorno local con **uv**: `uv sync` (liviano, sin TensorFlow) o `uv sync --extra local` (con TensorFlow, para probar modelos en CPU).
- Se entrena en **Colab (T4)**. En local solo se programa y se prueba con `PAPA_QUICK=1`.
- Código en `src/papa/`. El notebook es delgado: solo llama a funciones de `papa`. Se edita `notebooks/proyecto_papa.py` (jupytext) y luego se regenera el `.ipynb`; no se edita el `.ipynb` a mano.

## Reglas de método (no negociables)
1. **Particiones fijas:** todo lee `results/splits.csv`. Nunca vuelvas a particionar ni mezcles train/val/test.
2. **PlantDoc (`field`) es solo prueba:** nunca se usa para entrenar, ajustar hiperparámetros ni hacer early stopping.
3. Se selecciona con `val` y se reporta en `test` y `field`. Nunca se decide mirando `test`.
4. **3 semillas** (`config.ACTIVE_SEEDS`) en cada experimento; se reporta media ± desviación.
5. Cada resultado se registra con `experiments.log_result()` (un CSV por experimento en `results/experiments/`). Ningún número del informe sale de otro lado.
6. Métrica principal: macro-F1 y F1 por clase. La accuracy sola no basta, porque hay desbalance.
7. Los modelos Keras reciben píxeles en [0, 255]; el preprocesamiento y la augmentation van **dentro** del modelo (SPEC §2).
8. Todo dataset, modelo preentrenado o código ajeno se cita (SPEC §9).

## Quién edita qué
| Archivo | Dueño |
|---|---|
| `config.py`, `utils.py`, `data.py`, `metrics.py`, `experiments.py`, `baselines.py`, `train.py`, `scripts/` | A |
| `models.py` | A: `build_mlp` · B: `build_cnn`, `build_mobilenet` |
| `gradcam.py`, `analysis.py`, `demo.py`, `notebooks/` | B |
| `docs/SPEC.md`, `CLAUDE.md`, `README.md` | Ambos (avisar en el issue) |

Si necesitas tocar un archivo del otro, coméntalo antes en el issue.

## Estilo de código
- Simple antes que elegante: funciones cortas, sin abstracciones que no se usen.
- **Cada integrante debe poder explicar cada línea.** Los comentarios explican el *porqué* (decisiones de método, trampas que se evitan); no repiten lo que el código ya dice.
- Docstrings breves en las funciones públicas. Identificadores en inglés; comentarios, textos y figuras en español.

## Git
- **Conventional Commits** en español: `feat:`, `fix:`, `docs:`, `chore:`, `refactor:`, `test:`. Si el commit cierra un issue, `Closes #n` en el cuerpo.
- Commits pequeños; `git pull --rebase` antes de `git push`.
- No se suben `data/`, `results/models/` ni archivos personales.

## Comandos
```bash
uv sync                                   # dependencias livianas
uv sync --extra local                     # + TensorFlow (CPU) para probar modelos
uv run pytest -q                          # pruebas
uv run python -m papa.data                # descarga + splits.csv + figuras 01–02
uv run jupytext --to ipynb notebooks/proyecto_papa.py
```
