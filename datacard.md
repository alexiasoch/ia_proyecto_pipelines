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