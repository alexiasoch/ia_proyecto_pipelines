# Pipeline ADAS: Riesgo de Colisión con Peatones

Pipeline modular de Machine Learning que predice si un escenario vehicular
representa un **riesgo crítico de colisión contra un peatón**
(`collision_risk_level`: `1` = crítico, `0` = bajo/moderado).

> El dataset es **simulado** (1,500 registros generados por el propio
> proyecto); no contiene datos reales de sensores. El detalle de las
> variables está en [`datacard.md`](datacard.md).

## Estructura del proyecto

```
├── config_pedestrian.yaml   # rutas, features, split e hiperparámetros
├── Makefile                 # orquesta todas las etapas
├── requirements.txt         # dependencias con versiones fijas
├── datacard.md              # documentación del dataset
├── data/
│   ├── raw/                 # datos generados (con nulos simulados)
│   ├── processed/           # datos limpios (sin duplicados)
│   └── splits/              # train / val / test (estratificados)
├── models/                  # pipeline entrenado (.joblib)
├── notebooks/               # versiones explicadas de cada etapa
└── src/
    ├── common.py            # carga de config y métricas compartidas
    ├── generate_or_fetch_data.py
    ├── PedestrianCleaning.py
    ├── PedestrianSplit.py
    ├── PedestrianTrain.py
    ├── PedestrianVal.py
    └── PedestrianTest.py
```

## Cómo ejecutar

Requisitos: Python 3.12+ (probado con 3.14) y `make`.

```bash
make env   # crea el venv e instala dependencias (solo la primera vez)
make all   # pipeline completo
```

`make all` ejecuta, en orden:

| Target | Script | Qué hace |
|---|---|---|
| `setup` | `generate_or_fetch_data.py` | Genera el dataset simulado (1,500 filas) con nulos |
| `clean-data` | `PedestrianCleaning.py` | Elimina duplicados |
| `split` | `PedestrianSplit.py` | Divide en train/val/test (900/300/300, estratificado) |
| `train` | `PedestrianTrain.py` | Entrena el pipeline y lo guarda en `models/` |
| `validate` | `PedestrianVal.py` | Evalúa en validación |
| `test` | `PedestrianTest.py` | Evaluación final en test (una sola vez) |

Cada etapa puede correrse por separado, p. ej. `make train`.

## Modelo

`Pipeline` de scikit-learn:

- **Numéricas** (`speed_mph`, `distance_m`, `visibility_lux`, `pedestrian_age`):
  imputación por mediana + `StandardScaler`.
- **Categóricas** (`weather`, `lighting_condition`, `urban_context`):
  imputación por moda + `OneHotEncoder(handle_unknown="ignore")`.
- **Clasificador**: `RandomForestClassifier` (100 árboles, `max_depth=8`).

La imputación y el escalado se ajustan **solo con train** (dentro del
pipeline), evitando *data leakage*.

## Resultados (con `random_state=42`)

| Conjunto | Accuracy | Recall clase crítica (1) | ROC-AUC |
|---|---|---|---|
| Validación | 0.9233 | 0.84 | 0.9868 |
| Test (final) | 0.9267 | 0.81 | 0.9796 |

En un sistema de seguridad el error caro es el **falso negativo** (no alertar
de un riesgo crítico): por eso se reporta el recall de la clase 1 y no solo
la exactitud.

## Limitaciones

- El target se genera con una fórmula determinista sobre las features, así
  que una exactitud alta es esperable; no es un resultado sobre datos reales.
- `pedestrian_age` y `urban_context` no influyen en el target simulado.
- Ver más en `datacard.md`.
