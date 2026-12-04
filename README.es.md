# Detección y localización de faltas en baterías con XGBoost

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![XGBoost](https://img.shields.io/badge/XGBoost-multiclass-1F6FB2) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

*[Read in English](README.md)*

Este modelo detecta **si** se ha producido una falta eléctrica (cortocircuito parcial) en un pack de baterías de ion-litio de 9 celdas, **dónde** está y **en qué régimen** (carga o descarga). Le bastan las **temperaturas** de las celdas, la **corriente** del pack y el **estado de carga**, sin monitorizar la corriente de cada celda.

> 🎓 **Trabajo Fin de Grado** defendido al finalizar el **Grado en Ingeniería de la Energía** en la Universidad Politécnica de Madrid (ETSI Minas y Energía), 2026. *Título: «Detección de fallos en baterías mediante Inteligencia Artificial: desarrollo de un modelo XGBoost basado en perfiles de temperatura»*. Tutor: Daniel Serrano Jiménez.

<p align="center">
  <img src="reports/figures/inference_test_case_11.png" width="80%" alt="Predicción sobre un ensayo completo no visto: sano hasta la falta en t = 321 s, después clase 11">
</p>

*Ensayo completo no visto por el modelo (Test Case 11: descarga, falta en los strings 1 y 2 y en bornes, provocada en t = 321 s). El modelo se mantiene en «descarga sana» (clase 1) y salta a la clase correcta en el instante en que aparece la falta.*

---

## Por qué funciona: la física

Un cortocircuito parcial hace que por el string afectado circule una corriente distinta a la de los strings sanos. Al cambiar las pérdidas por efecto Joule, **ese string se calienta de forma diferente al resto**:

- En **descarga**, se calienta más deprisa.
- En **carga**, se calienta menos que los demás.

La falta deja así una **huella térmica espacial** en el pack. El modelo aprende a leerla a partir de cómo se desvía en el tiempo la temperatura de cada celda respecto a la media del pack.

## Planteamiento

| | |
|---|---|
| **Sistema** | Pack 3S3P (3 celdas cilíndricas en serie por string × 3 strings en paralelo); modelo eléctrico Thevenin de 1er orden acoplado a un modelo térmico, en MATLAB/Simulink |
| **Faltas** | Resistencias de cortocircuito en el string 1, el 2, el 3 y en bornes, en todas sus combinaciones: 2⁴ combinaciones × 2 regímenes = **32 clases** |
| **Clases** | 1–16 = **descarga** (1 = sano); 17–32 = **carga** (17 = sano). Lista completa en [`inference.py`](inference.py) |
| **Dataset** | **1.912 simulaciones** de 601 s (~60 por clase; 1,15 M filas), generadas con Simulink Test Manager a partir del modelo de [`simulink/`](simulink/). Corriente (3,5–21 A), resistencia de falta (1–10 Ω) e instante de falta (50–600 s) aleatorios |
| **Entradas** | 9 temperaturas de celda, su variación, corriente del pack, SOC y dSOC/dt |

## Enfoque

1. **Etiquetado.** Cada ensayo con falta empieza en la clase sana de su régimen. El inicio de la falta se localiza automáticamente con reglas físicas (saltos en la variación de temperatura y cambios en la pendiente térmica), y a partir de ese instante las filas toman la etiqueta de la falta. Los ensayos en los que no se detecta el inicio se descartan (23 de 1.912).
2. **Ingeniería de variables.** Ventanas deslizantes de 30 s (paso 5 en entrenamiento y 1 en inferencia) sobre 22 señales base:
   - variación de temperatura de cada celda (`Vt_i`);
   - **desviación de cada celda respecto a la temperatura media** (`T_i_dev`), que es la que contiene la huella espacial;
   - pendiente de la temperatura media;
   - SOC, dSOC/dt y corriente.

   Cada ventana se resume con 6 estadísticos (media, desviación típica, pendiente, último valor, mínimo y máximo), en total **132 variables**.
3. **Modelo.** XGBoost multiclase (`hist`; usa GPU si hay).
   - Hiperparámetros y tamaño de ventana ajustados con **Optuna** (30 pruebas).
   - El ajuste usa `StratifiedGroupKFold` de 3 particiones **agrupadas por simulación** y optimiza la precisión ponderada para reducir falsas alarmas.
4. **Inferencia.** Admite una exportación cruda de Simulink (o un archivo ya preprocesado) y reconstruye las mismas variables. Después predice una clase cada segundo, informa del régimen, de la clase final y del primer instante estable de falta, y genera la gráfica temporal.

> **¿Por qué XGBoost?** Primero se probó una LSTM, pero costaba mejorar su precisión. Los árboles con gradient boosting sobre estadísticos de ventana con sentido físico resultaron más precisos, funcionan en una CPU normal y son más interpretables.

## Resultados

Todas las métricas se calculan sobre **284 simulaciones reservadas** (15 %, estratificadas por clase) que el modelo no vio ni en el entrenamiento ni en el ajuste.

**Por ensayo completo.** Refleja el uso real: al terminar el ensayo, ¿ha acertado?

| Métrica | Valor |
|---|---|
| Régimen identificado (carga o descarga) | **100 %** |
| Ensayos con falta marcados como falta | **99,6 %** (263 / 264) |
| Ensayos con falta con la **ubicación exacta** | **87,9 %** |
| Ensayos sanos que acaban con una falsa alarma | 3 / 20 |

**Por ventana** (32.660 ventanas de test): accuracy **0,90**, F1 ponderado **0,90** y F1 macro **0,84**. El informe completo está en [`models/classification_report.txt`](models/classification_report.txt).

<p align="center">
  <img src="reports/figures/confusion_matrix.png" width="85%" alt="Matriz de confusión sobre simulaciones no vistas">
</p>

**Dónde falla y por qué tiene sentido físico.** La mayoría de los errores vienen de unos pocos pares de faltas **espacialmente simétricas**:

- falta en **bornes**;
- falta en **los tres strings**;
- falta en los tres strings **y además** en bornes.

En los tres casos todos los strings se ven afectados por igual, así que no hay asimetría térmica que el modelo pueda aprovechar. Ejemplos: 9 ↔ 12, 4 ↔ 9, 25 ↔ 20 / 28, 20 ↔ 28. Para distinguirlas, el siguiente paso natural sería añadir alguna señal que no sea térmica (por ejemplo, la tensión en bornes).

Las variables más informativas son los estadísticos de dSOC/dt y de la corriente (separan el régimen y la severidad de la falta), seguidas de las **pendientes de las desviaciones térmicas de cada celda** (localizan el string).

<p align="center">
  <img src="reports/figures/feature_importance_gain.png" width="60%" alt="Importancia de variables por ganancia">
</p>

### Nota sobre la evaluación (memoria frente a este repositorio)

La memoria del TFG da un **96 % de accuracy**. Esa cifra salió de un reparto aleatorio de train/test **por ventana**. Como las ventanas se solapan (de 30 s, cada 5 s), ventanas casi idénticas de una misma simulación quedaban a ambos lados del reparto, y la cifra salía optimista.

En este repositorio el reparto se hace **por simulación**, que es la estimación honesta de cómo rinde el modelo ante un ensayo nuevo:

- 0,90 por ventana;
- 87,9 % de ubicación exacta por ensayo.

El ajuste de hiperparámetros ya estaba agrupado por simulación, así que no se ve afectado.

## Estructura del repositorio

```
├── config.yaml              # Rutas, umbrales de etiquetado, hiperparámetros por defecto
├── optimize.py              # Búsqueda con Optuna (CV agrupada por simulación)
├── train.py                 # Entrenamiento final + evaluación en simulaciones no vistas
├── evaluate.py              # Evaluación por ensayo (clase final de cada simulación de test)
├── inference.py             # Predicción sobre un ensayo nuevo (CSV crudo de Simulink o preprocesado)
├── core/
│   ├── preprocessing.py     # Etiquetado, filtrado, variables derivadas, conversión de datos crudos
│   ├── features.py          # Ventanas deslizantes + estadísticos
│   ├── model.py             # Wrapper de XGBoost (GPU→CPU), métricas, gráficas
│   └── utils.py             # Configuración, rutas, detección de dispositivo, E/S del modelo
├── models/                  # Modelo entrenado, hiperparámetros, métricas
├── reports/figures/         # Matriz de confusión, importancia de variables, ejemplos de inferencia
├── simulink/                # Modelo de la batería en MATLAB/Simulink con el que se generó el dataset
└── data/
    ├── examples/            # Ensayos pequeños para probar la inferencia
    └── (dataset .parquet)   # Se descarga de Releases (ver abajo)
```

## Uso rápido

```bash
git clone https://github.com/miguelperezolcina/battery-fault-detection-xgboost.git
cd battery-fault-detection-xgboost
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Inferencia con el modelo entrenado.** Funciona sin descargar nada más; no hace falta el dataset:

```bash
python inference.py data/examples/test_case_11_discharge.csv   # ensayo no visto, clase real 11
python inference.py data/examples/test_case_23_charge.csv      # ensayo no visto, clase real 23
python inference.py data/examples/raw_simulink_export.csv      # formato crudo de Simulink
```

Los resultados (gráfica temporal y predicción segundo a segundo) se guardan en `results/`.

**Reproducir el entrenamiento y la evaluación:**

1. Descarga `Dataset_con_I_soc-real.parquet` (132 MB) de la [última release](https://github.com/miguelperezolcina/battery-fault-detection-xgboost/releases/latest) y colócalo en `data/`.
2. Ejecuta:

```bash
python optimize.py --n-trials 30                           # opcional, lento
python train.py --params models/optimized_params.yaml       # unos minutos en CPU
python evaluate.py
```

## Limitaciones

- **Solo datos simulados.** La temperatura ambiente es fija (298 K) y no hay envejecimiento de celdas, ruido ni deriva de sensores. Los modelos de árboles no extrapolan fuera de los rangos con los que se entrenaron.
- **Etiquetas basadas en reglas.** El inicio de la falta se etiqueta con umbrales físicos, así que cualquier error al detectarlo se convierte en ruido en las etiquetas.
- **Faltas simétricas.** Son difíciles de separar solo con temperatura (ver Resultados).
- **Artefactos de simulación.** El dataset se publica tal como se generó. Una simulación (Test Case 30) presenta un artefacto numérico, con temperaturas no físicas.

## Tecnologías

Python · pandas · NumPy · XGBoost · scikit-learn · Optuna · Matplotlib / seaborn · MATLAB / Simulink (generación de datos)

## Créditos

- **Autor:** Miguel Pérez Olcina · [GitHub](https://github.com/miguelperezolcina)
- **Tutor:** Daniel Serrano Jiménez (Departamento de Energía y Combustibles, UPM), autor también del modelo base de batería en Simulink, que en este trabajo se amplió con la inyección de faltas (incluido en [`simulink/`](simulink/) con su permiso).

Código publicado bajo [licencia MIT](LICENSE).
