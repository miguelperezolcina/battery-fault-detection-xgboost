# Battery model (MATLAB / Simulink)

*Modelo de la batería con el que se generó el dataset. Versión en español más abajo.*

These are the MATLAB/Simulink files used to simulate the battery pack and generate the training dataset (`Dataset_con_I_soc-real.parquet`, available in the repository [Releases](https://github.com/miguelperezolcina/battery-fault-detection-xgboost/releases/latest)).

| File | Description |
|---|---|
| `modelo3S3P_comp.slx` | **Final pack model**: 3S3P pack (3 cells in series × 3 strings in parallel) with an electro-thermal model per cell and **parameterised fault injection** in each string and at the pack terminals. Simulation time: 600 s. Logs temperature, current, power, voltage and SOC of every cell. |
| `modelocelda.slx` | Single-cell model (1st-order Thevenin equivalent circuit + thermal model + SOC), the building block of the pack. |
| `modulo3S3Pparametros_2.m` | Parameter script. **Run it before simulating**: cell geometry, OCV/R0/R1/C1 look-up tables vs SOC and temperature, thermal resistances, capacity, initial SOC, current set-point and fault settings. |
| `Figura.m` | Plots the final temperature of the 9 cells as a 3×3 heat map (spatial thermal fingerprint of a fault). |

## How to run

1. Open MATLAB in this folder and run `modulo3S3Pparametros_2.m`.
2. Open `modelo3S3P_comp.slx` and simulate. The results are logged in `out.logsout`.
3. Optional: run `Figura.m` to plot the thermal map of the pack.

**Fault and operating-point settings** (in `modulo3S3Pparametros_2.m`):

- `final_value_i`: pack current. Positive values mean discharge and negative values mean charge. Set `SOC0 = 1` for discharge and `SOC0 = 0` for charge.
- `final_value_s1`, `final_value_s2`, `final_value_s3`, `final_value_b`: short-circuit resistance in strings 1, 2, 3 and at the terminals.
- `step_time_s1`, `step_time_s2`, `step_time_s3`, `step_time_b`: instant at which each fault is applied. A value above the 600 s simulation time means *no fault*.

The dataset was generated in batch with Simulink Test Manager. Each run randomised the current (3.5–21 A), the fault resistance (1–10 Ω) and the fault instant (50–600 s), across the 32 combinations of fault location and regime, for a total of 1,912 runs. The batch configuration file is not included; any run can be reproduced by setting the variables above.

**Requirements:** MATLAB/Simulink **R2025b** (the files were saved with this release), Simscape and Simscape Electrical.

**Credits:** the base battery model was developed by **Daniel Serrano Jiménez** (thesis supervisor, UPM) and is published here with his permission. Miguel Pérez Olcina adapted it for this work and added the fault injection.

---

## Español

Archivos de MATLAB/Simulink con los que se simuló el pack de baterías y se generó el dataset de entrenamiento.

| Archivo | Descripción |
|---|---|
| `modelo3S3P_comp.slx` | **Modelo final del pack**: 3S3P con modelo electrotérmico por celda e **inyección parametrizada de faltas** en cada string y en bornes. Simula 600 s. |
| `modelocelda.slx` | Modelo de una celda (circuito equivalente Thevenin de 1er orden + modelo térmico + SOC). |
| `modulo3S3Pparametros_2.m` | Script de parámetros. **Ejecutarlo antes de simular**. |
| `Figura.m` | Mapa de calor 3×3 con la temperatura final de las 9 celdas. |

**Uso:**
1. Ejecuta `modulo3S3Pparametros_2.m`.
2. Abre `modelo3S3P_comp.slx` y simula.
3. Opcionalmente, ejecuta `Figura.m` para ver el mapa térmico.

**Ajustes de falta y punto de operación:**
- `final_value_i`: corriente del pack (positiva en descarga y negativa en carga). Ajusta `SOC0` a 1 en descarga y a 0 en carga.
- `final_value_s*` / `final_value_b`: resistencia de cortocircuito en cada string y en bornes.
- `step_time_*`: instante de aplicación de cada falta. Un valor mayor que 600 s significa *sin falta*.

El dataset se generó por lotes con Simulink Test Manager. En cada ensayo se aleatorizaron la corriente (3,5–21 A), la resistencia de falta (1–10 Ω) y el instante de falta (50–600 s), en las 32 combinaciones de ubicación de falta y régimen, hasta un total de 1.912 ensayos.

**Requisitos:** MATLAB/Simulink **R2025b**, Simscape y Simscape Electrical.

**Créditos:** el modelo base de batería es de **Daniel Serrano Jiménez** (tutor del TFG, UPM) y se publica con su permiso. Miguel Pérez Olcina lo adaptó para este trabajo y añadió la inyección de faltas.
