"""
generar_datos.py — crea data/estudiantes_sinteticos.csv (datos SINTÉTICOS).

El cuaderno original entrenaba el árbol con 10 estudiantes. Con tan pocos
casos no se puede evaluar el modelo, así que se genera un conjunto de 600
estudiantes ficticios con una semilla fija (siempre salen los mismos).
No contiene datos de personas reales.

Cómo se etiqueta el riesgo (regla documentada en data/metodologia_crisp_dm.txt):
se suman puntos por cada señal y se agrupan en bajo (0-2), medio (3-6) y alto (7-12).
  Promedio:        < 6 -> 3, < 7 -> 2, < 8 -> 1
  Asistencia (%):  < 70 -> 3, < 80 -> 2, < 90 -> 1
  Tareas (%):      < 50 -> 2, < 70 -> 1
  Exámenes:        < 6 -> 2, < 7 -> 1
  Reprobadas:      >= 3 -> 2, >= 1 -> 1
Después se cambia el nivel de un 5% de los casos al nivel vecino (ruido), porque
en la realidad dos estudiantes con datos parecidos no siempre terminan igual.

Uso:  python generar_datos.py
"""

import csv
import os

import numpy as np

SEMILLA = 42
N = 600
RUIDO = 0.05
COLUMNAS = ["calificacion_promedio", "porcentaje_asistencia", "tareas_entregadas_pct",
            "calificacion_examenes", "materias_reprobadas_prev", "nivel_riesgo"]

# Los 10 estudiantes del cuaderno original (frfrf.ipynb), sin cambios.
ORIGINALES = [
    [9.2, 95, 95, 9.0, 0, "Riesgo bajo"],
    [8.5, 90, 88, 8.4, 0, "Riesgo bajo"],
    [8.0, 85, 80, 7.8, 1, "Riesgo bajo"],
    [7.4, 78, 70, 7.2, 1, "Riesgo medio"],
    [7.0, 72, 65, 6.8, 2, "Riesgo medio"],
    [6.5, 80, 60, 6.4, 2, "Riesgo medio"],
    [5.8, 65, 50, 5.5, 2, "Riesgo alto"],
    [5.2, 55, 40, 5.0, 3, "Riesgo alto"],
    [4.5, 50, 30, 4.2, 4, "Riesgo alto"],
    [6.0, 58, 45, 5.8, 3, "Riesgo alto"],
]
NIVELES = ["Riesgo bajo", "Riesgo medio", "Riesgo alto"]


def puntos_riesgo(prom, asis, tareas, exam, reprob) -> int:
    p = 0
    p += 3 if prom < 6 else 2 if prom < 7 else 1 if prom < 8 else 0
    p += 3 if asis < 70 else 2 if asis < 80 else 1 if asis < 90 else 0
    p += 2 if tareas < 50 else 1 if tareas < 70 else 0
    p += 2 if exam < 6 else 1 if exam < 7 else 0
    p += 2 if reprob >= 3 else 1 if reprob >= 1 else 0
    return p


def nivel_por_puntos(p: int) -> str:
    return "Riesgo alto" if p >= 7 else "Riesgo medio" if p >= 3 else "Riesgo bajo"


def generar(n: int = N, semilla: int = SEMILLA) -> list[list]:
    rng = np.random.default_rng(semilla)
    filas = []
    for _ in range(n):
        a = rng.normal()  # "desempeño" latente del estudiante
        prom = float(np.clip(7.6 + 1.1 * a + rng.normal(0, 0.5), 0, 10))
        exam = float(np.clip(prom + rng.normal(-0.2, 0.7), 0, 10))
        asis = float(np.clip(86 + 9 * a + rng.normal(0, 8), 30, 100))
        tareas = float(np.clip(78 + 15 * a + rng.normal(0, 12), 0, 100))
        reprob = int(np.clip(rng.poisson(max(0.1, 1.0 - 0.8 * a)), 0, 8))
        prom, exam, asis, tareas = round(prom, 1), round(exam, 1), round(asis), round(tareas)
        nivel = nivel_por_puntos(puntos_riesgo(prom, asis, tareas, exam, reprob))
        if rng.random() < RUIDO:
            i = NIVELES.index(nivel)
            nivel = NIVELES[1] if i != 1 else NIVELES[int(rng.choice([0, 2]))]  # al nivel vecino
        filas.append([prom, asis, tareas, exam, reprob, nivel])
    return filas


if __name__ == "__main__":
    filas = ORIGINALES + generar()
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "estudiantes_sinteticos.csv")
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNAS)
        w.writerows(filas)
    conteo = {n: sum(1 for f in filas if f[-1] == n) for n in NIVELES}
    print(f"{len(filas)} estudiantes guardados en {ruta}: {conteo}")
