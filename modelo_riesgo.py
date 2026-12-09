"""
modelo_riesgo.py — Árbol de decisión que clasifica el riesgo de reprobar.

Se entrena al arrancar el servidor con data/estudiantes_sinteticos.csv (tarda
menos de un segundo), así no hay que guardar archivos .pkl que dependen de la
versión de scikit-learn. Sigue CRISP-DM:
  - Preparación: se separa 80% para entrenar y 20% para evaluar (estratificado).
  - Modelado: se elige la profundidad del árbol (3 a 8) con validación cruzada.
  - Evaluación: exactitud, recall por nivel y matriz de confusión en el 20%.
  - Resultados: nivel, probabilidad, reglas del árbol que llevaron a la decisión,
    señales de alerta y acciones de apoyo sugeridas.

La clasificación es una SEÑAL DE ALERTA para el personal docente, no una
decisión sobre el estudiante.
"""

import csv
import os

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

VARIABLES = ["calificacion_promedio", "porcentaje_asistencia", "tareas_entregadas_pct",
             "calificacion_examenes", "materias_reprobadas_prev"]
NOMBRES = {
    "calificacion_promedio": "Calificación promedio",
    "porcentaje_asistencia": "Asistencia",
    "tareas_entregadas_pct": "Tareas entregadas",
    "calificacion_examenes": "Calificación de exámenes",
    "materias_reprobadas_prev": "Materias reprobadas antes",
}
UNIDADES = {"porcentaje_asistencia": " %", "tareas_entregadas_pct": " %"}
NIVELES = ["Riesgo bajo", "Riesgo medio", "Riesgo alto"]

MENSAJES = {  # los mismos del cuaderno original
    "Riesgo bajo": "el estudiante mantiene un rendimiento adecuado.",
    "Riesgo medio": "se recomienda prestar atención a su desempeño.",
    "Riesgo alto": "se recomienda buscar apoyo académico.",
}
ACCIONES = {
    "Riesgo bajo": [
        "Reconocer su esfuerzo y mantener el seguimiento normal del grupo.",
    ],
    "Riesgo medio": [
        "Platicar en privado con el estudiante esta semana para conocer cómo va.",
        "Revisar juntos las tareas o temas pendientes y acordar fechas.",
        "Invitarlo a asesorías de la materia.",
        "Volver a revisar sus datos en 2 semanas.",
    ],
    "Riesgo alto": [
        "Contactar al estudiante esta semana, en privado y sin etiquetarlo.",
        "Canalizarlo con su tutor o tutora para armar un plan de recuperación.",
        "Ofrecer asesorías académicas y, si hay causas personales, orientación psicopedagógica.",
        "Dar seguimiento semanal hasta que mejoren las señales.",
    ],
}
AVISO = ("Esta clasificación es una señal de alerta para ofrecer apoyo a tiempo, no una decisión "
         "final sobre el estudiante. Debe revisarla el personal docente junto con lo que conoce del "
         "estudiante. El modelo se entrenó con datos sintéticos de ejemplo.")


def _formato(variable: str, valor: float) -> str:
    if variable == "materias_reprobadas_prev":
        return f"{valor:g}"
    if variable in UNIDADES:
        return f"{valor:g}{UNIDADES[variable]}"
    return f"{valor:.1f}"


class ModeloRiesgo:
    def __init__(self, ruta_csv: str, aprobatoria: float = 7.0):
        self.aprobatoria = aprobatoria
        X, y = self._cargar(ruta_csv)
        self.n_datos = len(y)
        self.distribucion = {n: int((y == n).sum()) for n in NIVELES}

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        busqueda = GridSearchCV(
            DecisionTreeClassifier(random_state=42, min_samples_leaf=3),
            {"max_depth": list(range(3, 9))},
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            scoring="accuracy",
        )
        busqueda.fit(X_tr, y_tr)
        self.arbol: DecisionTreeClassifier = busqueda.best_estimator_

        pred = self.arbol.predict(X_te)
        self.metricas = {
            "datos_totales": self.n_datos,
            "datos_entrenamiento": len(y_tr),
            "datos_prueba": len(y_te),
            "distribucion": self.distribucion,
            "profundidad_elegida": int(busqueda.best_params_["max_depth"]),
            "exactitud_validacion_cruzada": round(float(busqueda.best_score_), 3),
            "exactitud_prueba": round(float(accuracy_score(y_te, pred)), 3),
            "recall_por_nivel": {n: round(float(r), 3) for n, r in zip(
                NIVELES, recall_score(y_te, pred, labels=NIVELES, average=None, zero_division=0))},
            "matriz_confusion": {
                "filas_real_columnas_predicho": NIVELES,
                "valores": confusion_matrix(y_te, pred, labels=NIVELES).tolist(),
            },
            "importancia_variables": {NOMBRES[v]: round(float(i), 3)
                                      for v, i in zip(VARIABLES, self.arbol.feature_importances_)},
            "hojas": int(self.arbol.get_n_leaves()),
        }
        self.reglas_texto = export_text(self.arbol, feature_names=[NOMBRES[v] for v in VARIABLES], decimals=1)

    @staticmethod
    def _cargar(ruta: str):
        with open(ruta, encoding="utf-8") as f:
            filas = list(csv.DictReader(f))
        X = np.array([[float(r[v]) for v in VARIABLES] for r in filas])
        y = np.array([r["nivel_riesgo"] for r in filas])
        return X, y

    def _ruta(self, x: np.ndarray) -> list[str]:
        """Reglas del árbol que siguió este estudiante (explicación de la decisión)."""
        t = self.arbol.tree_
        nodos = self.arbol.decision_path(x.reshape(1, -1)).indices
        limites: dict[tuple[str, str], float] = {}  # (variable, signo) -> umbral más ajustado
        for nodo in nodos:
            if t.children_left[nodo] == t.children_right[nodo]:  # hoja
                continue
            var = VARIABLES[t.feature[nodo]]
            umbral = float(t.threshold[nodo])
            signo = "≤" if x[t.feature[nodo]] <= umbral else ">"
            previo = limites.get((var, signo))
            if previo is None or (signo == "≤" and umbral < previo) or (signo == ">" and umbral > previo):
                limites[(var, signo)] = umbral
        reglas, vistas = [], set()
        for (v, _signo) in limites:
            if v in vistas:
                continue
            vistas.add(v)
            bajo, alto = limites.get((v, ">")), limites.get((v, "≤"))
            if bajo is not None and alto is not None:
                reglas.append(f"{NOMBRES[v]} entre {_formato(v, round(bajo, 1))} y {_formato(v, round(alto, 1))}")
            elif alto is not None:
                reglas.append(f"{NOMBRES[v]} ≤ {_formato(v, round(alto, 1))}")
            else:
                reglas.append(f"{NOMBRES[v]} > {_formato(v, round(bajo, 1))}")
        return reglas

    def _senales(self, d: dict) -> list[dict]:
        """Señales de alerta concretas (independientes del árbol) para orientar el apoyo."""
        s = []
        if d["porcentaje_asistencia"] < 80:
            s.append({"variable": "Asistencia", "detalle": f"asistencia de {d['porcentaje_asistencia']:g} % (menor a 80 %)",
                      "sugerencia": "Preguntar las causas de las faltas (transporte, trabajo, salud) y si puede ponerse al corriente."})
        if d["tareas_entregadas_pct"] < 70:
            s.append({"variable": "Tareas entregadas", "detalle": f"entregó {d['tareas_entregadas_pct']:g} % de las tareas (menos de 70 %)",
                      "sugerencia": "Acordar un calendario para las entregas pendientes."})
        if d["calificacion_examenes"] < self.aprobatoria:
            s.append({"variable": "Exámenes", "detalle": f"exámenes con {d['calificacion_examenes']:.1f} (menor a {self.aprobatoria:g})",
                      "sugerencia": "Recomendar asesorías y técnicas de estudio antes del siguiente examen."})
        if d["calificacion_promedio"] < self.aprobatoria:
            s.append({"variable": "Calificación promedio", "detalle": f"promedio de {d['calificacion_promedio']:.1f} (menor a {self.aprobatoria:g})",
                      "sugerencia": "Revisar qué actividades pueden recuperar puntos."})
        if d["materias_reprobadas_prev"] >= 2:
            s.append({"variable": "Materias reprobadas antes", "detalle": f"{d['materias_reprobadas_prev']} materias reprobadas antes",
                      "sugerencia": "Revisar con su tutor la carga académica del cuatrimestre."})
        return s

    def evaluar(self, datos: dict) -> dict:
        x = np.array([float(datos[v]) for v in VARIABLES])
        nivel = str(self.arbol.predict(x.reshape(1, -1))[0])
        proba = self.arbol.predict_proba(x.reshape(1, -1))[0]
        probabilidades = {c: round(float(p), 2) for c, p in zip(self.arbol.classes_, proba)}
        return {
            "nivel": nivel,
            "mensaje": f"{nivel}: {MENSAJES[nivel]}",
            "probabilidades": {n: probabilidades.get(n, 0.0) for n in NIVELES},
            "certeza": round(float(max(proba)), 2),
            "reglas_del_arbol": self._ruta(x),
            "senales_de_alerta": self._senales(datos),
            "acciones_sugeridas": ACCIONES[nivel],
            "aviso": AVISO,
        }


def formatear(datos: dict, r: dict, alias: str | None = None) -> str:
    """Resumen corto para WhatsApp y la página de chat."""
    icono = {"Riesgo bajo": "🟢", "Riesgo medio": "🟡", "Riesgo alto": "🔴"}[r["nivel"]]
    quien = f" de {alias}" if alias else ""
    lineas = [
        f"{icono} Evaluación{quien}: {r['mensaje']}",
        f"Certeza del modelo: {r['certeza']:.0%}",
        "📊 Datos: " + ", ".join(f"{NOMBRES[v]} {_formato(v, datos[v])}" for v in VARIABLES),
    ]
    if r["reglas_del_arbol"]:
        lineas.append("🌳 Por qué: " + "; ".join(r["reglas_del_arbol"]))
    if r["senales_de_alerta"]:
        lineas.append("⚠️ Señales: " + "; ".join(s["detalle"] for s in r["senales_de_alerta"]))
    lineas.append("🤝 Apoyo sugerido:\n" + "\n".join(f"• {a}" for a in r["acciones_sugeridas"]))
    for s in r["senales_de_alerta"]:
        lineas.append(f"• {s['sugerencia']}")
    lineas.append(f"\nℹ️ {r['aviso']}")
    return "\n".join(lineas)
