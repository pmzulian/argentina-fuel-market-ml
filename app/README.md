# Presentación interactiva del proyecto

Aplicación retrospectiva de ocho capítulos. No muestra código, no entrena modelos, no descarga fuentes ni ejecuta la evaluación de Test. No es una prueba en sombra ni un servicio de pronósticos.

## Ejecución local

Desde la raíz del repositorio, con Python y un entorno virtual:

```powershell
python -m pip install -r app\requirements.txt
python -m streamlit run app\main.py
```

Los requisitos son independientes de los paquetes de entrenamiento. Para ejecutar las pruebas de la interfaz, además se necesita pytest:

```powershell
python -m pytest tests\test_streamlit_story.py -q
```

## Datos y procedencia

- `assets/final_test_metrics.csv` y `assets/final_test_predictions.csv` son copias de los resultados históricos de `reports/metrics/`, evaluación del 20 de octubre de 2026. La aplicación filtra y grafica las predicciones y métricas guardadas; no las recalcula.
- `assets/regression_eda_monthly_changes.csv` y `assets/regression_eda_period_summary.csv` son copias de los archivos homónimos de `reports/metrics/`: datos agregados de la auditoría de precios, cuyo último mes completo es septiembre de 2026. Los gráficos de cobertura, precios y variaciones usan esos datos, no el CSV original de estaciones.
- El EDA permite elegir combustible y ver desde 2017 o el histórico completo. Los puntos representan observaciones sin interpolar; se muestran también las variaciones de baja cobertura y los extremos del período seleccionado. El umbral provisional es el 80% de la mediana de estaciones en meses observados del desarrollo hasta 2023; exige cobertura en ambos meses para clasificar la variación. Es distinto del filtro `flag_legacy` del modelo final y no garantiza representatividad.
- Para el kit de diapositivas, la imagen de variaciones se genera con los CSV agregados anteriores; las imágenes originales de cobertura, niveles y predicciones son copias históricas de `reports/figures/`. Los gráficos de cobertura y EDA de la aplicación usan los CSV agregados.
- La sección K-Means lee los CSV versionados de `data/processed/` y presenta gráficos interactivos de métricas y PCA. La validación comprende 2021–2023, con ajuste hasta 2020; no utiliza el Test desde 2024.
- Los gráficos estáticos `final_test_razones_ic.png`, `kmeans_train_pca_grupos.png` y `kmeans_validacion_estabilidad.png` se generan desde los CSV históricos de `assets/` y `data/processed/`, sin reajustar modelos. Para regenerarlos, con los requisitos principales instalados: `python app\generar_graficos_modelos.py`. El PCA y la estabilidad por ventanas corresponden al candidato conjunto fijo; la distancia se presenta para los tres candidatos congelados.
- Los indicadores, filtros y gráficos muestran únicamente los snapshots históricos; las bandas de la razón de MAE describen incertidumbre de la comparación, no precios futuros.
- Los snapshots y figuras no se actualizan automáticamente. Antes de publicar o actualizar, verificar procedencia, licencias y coherencia de los datos. No ejecutar de nuevo el Test para preparar la aplicación.
- El guion completo está en `docs/guion_presentacion_streamlit_hidrocarburos.md`, que está excluido localmente de Git; la aplicación no depende de él al ejecutarse.

Para regenerar la imagen estática de variaciones usada en las diapositivas a partir del snapshot existente, sin volver a ejecutar la auditoría ni los modelos, instalar primero los requisitos principales y ejecutar desde la raíz:

```powershell
@'
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from src.visualization.regression_eda import _monthly_changes_figure

assets = Path("app") / "assets"
changes = pd.read_csv(assets / "regression_eda_monthly_changes.csv", parse_dates=["fecha"])
figure = _monthly_changes_figure(changes)
figure.savefig(assets / "regression_eda_monthly_changes.png", dpi=180)
plt.close(figure)
'@ | python -
```

La imagen muestra el histórico completo con escala simétrica logarítmica y una vista lineal desde 2017; ambas conservan los extremos de su período y distinguen la cobertura de los dos meses.

## Community Cloud

Tras revisar y publicar los archivos de `app/` y los artefactos K-Means requeridos en el repositorio de GitHub, crear una aplicación en Streamlit Community Cloud, seleccionar el repositorio y rama, y usar `app/main.py` como archivo de entrada. Community Cloud puede localizar `app/requirements.txt` junto al archivo de entrada.

La aplicación es para audiencia pública: confirmar explícitamente la configuración de acceso y revisar que todos los datos versionados sean adecuados para su divulgación. Verificar los ocho capítulos y filtros tras el despliegue. Los archivos ignorados de `reports/` y `docs/` no estarán disponibles automáticamente; por eso la aplicación usa las copias indicadas arriba.

Los gráficos estáticos de `assets/` pueden adjuntarse a una presentación, conservando las fechas, unidades y limitaciones indicadas arriba.
