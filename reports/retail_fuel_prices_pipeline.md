# Retail fuel prices forecasting flow

> **Historical pilot:** this diagram describes an earlier grade-level exploration, not the final family-median evaluation. See the [final report](../INFORME_FINAL.md) for the completed study.

```mermaid
flowchart LR
    A["Secretaría de Energía<br/>Precios en Surtidor"] --> B["Descarga en streaming<br/>CSV histórico"]
    B --> C["Validación de fechas,<br/>productos y reportes"]
    C --> D["EDA por grado y provincia<br/>súper, premium, G2, G3"]
    D --> E["Último reporte diurno<br/>por estación/producto/mes"]
    E --> F["Features rezagadas<br/>lags, rolling, calendario"]
    F --> G["Backtesting temporal<br/>naive vs Ridge"]
    G --> H["Métricas, predicciones,<br/>README y figuras"]
    I["Hidrocarburos + macro<br/>master mensual nacional"] --> J["Join exploratorio por mes<br/>con cobertura reportada"]
    E --> J
    J --> F
```
