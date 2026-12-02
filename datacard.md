# Data Card: ADAS Pedestrian Risk Dataset

## 1. Descripción General
- **Dominio:** Sistemas Avanzados de Asistencia a la Conducción (ADAS) y Prevención de Colisiones con Peatones.
- **Objetivo:** Predecir si un escenario vehicular representa un riesgo crítico de colisión contra un peatón (`collision_risk_level`).
- **Instancias:** 1,500 registros simulados basados en distribuciones de telemetría y visibilidad urbana.

## 2. Variables de Entrada
- `speed_mph` (numérica): Velocidad instantánea del vehículo en millas por hora.
- `distance_m` (numérica): Distancia estimada al peatón en metros.
- `visibility_lux` (numérica): Nivel de iluminación ambiental medido en lux.
- `pedestrian_age` (numérica): Edad aproximada del peatón detectado.
- `weather` (categórica): Condición climática (`Despejado`, `Lluvia`, `Niebla`).
- `lighting_condition` (categórica): Iluminación (`Dia`, `Noche_Iluminada`, `Noche_Oscura`).
- `urban_context` (categórica): Tipo de vialidad (`Urbano`, `Suburbano`, `Carretera`).

## 3. Variable Objetivo
- `collision_risk_level`: Binaria (`1` = Riesgo Crítico, `0` = Riesgo Bajo/Moderado).

## 4. Transformaciones del Pipeline
- **Numéricas:** Imputación por mediana + Estandarización (`StandardScaler`).
- **Categóricas:** Imputación por valor más frecuente + Codificación One-Hot (`OneHotEncoder`).
- **Estimador:** Bosque Aleatorio (`RandomForestClassifier`).

## 5. Limitaciones
- **Target determinista:** `collision_risk_level` se genera aplicando un umbral (percentil 65) a una fórmula sobre `speed_mph`, `distance_m`, `visibility_lux`, `lighting_condition` y `weather`. Por ello el modelo alcanza exactitudes altas; el ejercicio demuestra el pipeline, no un desempeño real en carretera.
- **Variables informativas vs. ruido:** `pedestrian_age` y `urban_context` no participan en la fórmula del target.
- **Costo asimétrico de errores:** en seguridad, un falso negativo (no detectar un riesgo crítico) es más grave que una falsa alarma; por eso se reporta el recall de la clase 1 (~0.84 en validación) y no solo la exactitud.
- **Nulos simulados:** ~3% en `visibility_lux` y ~2% en `weather`, en filas independientes (semillas distintas).
- **Particiones:** train/val/test = 900/300/300, estratificadas por la variable objetivo (`random_state=42`).