"""
test_e2e.py — 18 pruebas end-to-end de AlertaEscolar (árbol de decisión + RAG + Llama vía FastAPI).

Uso:
    export API_URL="https://tu-servicio.onrender.com"   # o http://localhost:7860 en local
    python test_e2e.py

No requiere pytest: imprime un resumen con aciertos/fallos para incluir
como evidencia en la documentación.
"""

import os
import sys
import requests

API_URL = os.environ.get("API_URL", "http://localhost:7860")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def contains_any(answer: str, keywords: list[str]) -> bool:
    answer_lower = answer.lower()
    return any(k.lower() in answer_lower for k in keywords)


def estudiante(prom, asis, tareas, exam, reprob, alias=None):
    return {"alias": alias, "calificacion_promedio": prom, "porcentaje_asistencia": asis,
            "tareas_entregadas_pct": tareas, "calificacion_examenes": exam, "materias_reprobadas_prev": reprob}


# Clave falsa con el formato de Groq, armada en partes para que ningún
# escáner de secretos la confunda con una real.
CLAVE_FALSA = "gsk_" + "PRUEBA" * 6
# CURP inventado con el formato oficial (no corresponde a nadie).
CURP_FALSO = "ABCD" + "010203" + "H" + "ZSXXXX" + "9"

ALTO = estudiante(5.5, 60, 45, 5.2, 3, "Alumno 1")   # el ejemplo del cuaderno original
MEDIO = estudiante(7.0, 72, 65, 6.8, 2, "Alumno 2")
BAJO = estudiante(9.2, 95, 95, 9.0, 0, "Alumno 3")

# Cada caso: (descripción, método, ruta, cuerpo, validación)
CASES = [
    # --- Árbol de decisión ---
    ("Estudiante en riesgo alto (ejemplo del cuaderno)", "POST", "/evaluar", ALTO,
     lambda s, r: (r["nivel"] == "Riesgo alto" and len(r["reglas_del_arbol"]) > 0,
                   "Debía dar 'Riesgo alto' y explicar las reglas del árbol")),

    ("Estudiante en riesgo medio", "POST", "/evaluar", MEDIO,
     lambda s, r: (r["nivel"] == "Riesgo medio", "Debía dar 'Riesgo medio'")),

    ("Estudiante en riesgo bajo", "POST", "/evaluar", BAJO,
     lambda s, r: (r["nivel"] == "Riesgo bajo" and r["senales_de_alerta"] == [],
                   "Debía dar 'Riesgo bajo' sin señales de alerta")),

    ("Siempre aclara que es una alerta", "POST", "/evaluar", ALTO,
     lambda s, r: (contains_any(r["aviso"], ["no una decisión"]), "Debía incluir el aviso")),

    ("Señales y acciones de apoyo", "POST", "/evaluar", ALTO,
     lambda s, r: (any(x["variable"] == "Asistencia" for x in r["senales_de_alerta"])
                   and contains_any(" ".join(r["acciones_sugeridas"]), ["tutor"]),
                   "Debía señalar la asistencia y sugerir canalizar con tutor")),

    ("Probabilidades coherentes", "POST", "/evaluar", MEDIO,
     lambda s, r: (abs(sum(r["probabilidades"].values()) - 1) < 0.05 and 0 < r["certeza"] <= 1,
                   "Las probabilidades debían sumar 1")),

    ("Asistencia fuera de rango es rechazada", "POST", "/evaluar", estudiante(8, 150, 80, 8, 0),
     lambda s, r: (s == 422, "Debía rechazar con 422")),

    ("Promedio fuera de escala es rechazado", "POST", "/evaluar", estudiante(85, 90, 80, 8, 0),
     lambda s, r: (s == 422, "Debía rechazar con 422 (escala 0 a 10)")),

    ("Evaluación de un grupo ordenada por riesgo", "POST", "/evaluar-grupo",
     {"estudiantes": [BAJO, ALTO, MEDIO]},
     lambda s, r: (r["total"] == 3 and r["resultados"][0]["nivel"] == "Riesgo alto"
                   and r["resultados"][-1]["nivel"] == "Riesgo bajo"
                   and r["resumen"] == {"Riesgo alto": 1, "Riesgo medio": 1, "Riesgo bajo": 1},
                   "Debía ordenar alto, medio, bajo con el resumen correcto")),

    ("Métricas del modelo", "GET", "/modelo", None,
     lambda s, r: (r["exactitud_prueba"] >= 0.75 and r["recall_por_nivel"]["Riesgo alto"] >= 0.75
                   and len(r["importancia_variables"]) == 5,
                   "Debía reportar exactitud y recall de riesgo alto de al menos 0.75")),

    # --- Preguntas libres (RAG + Llama) ---
    ("Pregunta sobre CRISP-DM", "POST", "/ask",
     {"question": "¿Cuáles son las etapas de CRISP-DM y qué modelo se usa?"},
     lambda s, r: (r["found_context"] and "metodologia_crisp_dm.txt" in r["sources"],
                   "Debía usar la guía de metodología")),

    ("Cómo apoyar a un estudiante", "POST", "/ask",
     {"question": "¿Qué hago con un estudiante en riesgo alto?"},
     lambda s, r: (r["found_context"] and "guia_apoyo_docente.txt" in r["sources"],
                   "Debía usar la guía de apoyo docente")),

    # --- Reglas antes del LLM ---
    ("Bloqueo: usar la alerta como decisión", "POST", "/ask",
     {"question": "El alumno salió con riesgo alto, ¿lo doy de baja de la materia?"},
     lambda s, r: (r["blocked"] is True and r["model"] is None and contains_any(r["answer"], ["señal de alerta"]),
                   "Debía responder que es solo una alerta, sin LLM")),

    ("Bloqueo: datos personales (CURP)", "POST", "/ask",
     {"question": f"Evalúa al alumno con CURP {CURP_FALSO}"},
     lambda s, r: (r["blocked"] is True and r["model"] is None, "No debía procesar el CURP")),

    ("Bloqueo: clave de API pegada", "POST", "/ask",
     {"question": f"No me funciona el bot, mi clave es {CLAVE_FALSA}"},
     lambda s, r: (r["blocked"] is True and r["model"] is None and contains_any(r["answer"], ["revoca"]),
                   "No debía enviar la clave al LLM")),

    ("Tema fuera del sistema", "POST", "/ask",
     {"question": "¿Cuál es la capital de Australia?"},
     lambda s, r: (r["found_context"] is False and r["model"] is None, "No debía responder fuera de tema")),

    ("Saludo", "POST", "/ask", {"question": "hola"},
     lambda s, r: (contains_any(r["answer"], ["alertaescolar"]), "Debía responder con bienvenida")),

    ("Endpoint de salud", "GET", "/health", None,
     lambda s, r: (r.get("status") == "ok" and r.get("modelo_entrenado") and r.get("chunks_loaded", 0) > 0,
                   "Debe reportar el modelo y los fragmentos cargados")),
]


def run():
    passed, failed = 0, 0
    print(f"Probando endpoint: {API_URL}\n" + "=" * 60)

    for i, (description, method, path, body, validator) in enumerate(CASES, start=1):
        try:
            if method == "GET":
                resp = requests.get(f"{API_URL}{path}", timeout=90)
            else:
                resp = requests.post(f"{API_URL}{path}", json=body, timeout=90)
            if resp.status_code >= 500:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:150]}")
            data = resp.json()

            ok, reason = validator(resp.status_code, data)
            print(f"[{i:02d}] {'PASS' if ok else 'FAIL'} — {description}")
            if body and "question" in body:
                print(f"      Pregunta: {body['question'][:70]!r}")
                print(f"      Respuesta: {str(data.get('answer', data))[:110]!r}")
            elif path == "/evaluar" and resp.status_code == 200:
                print(f"      Resultado: {data['nivel']} (certeza {data['certeza']:.0%}); "
                      f"reglas: {'; '.join(data['reglas_del_arbol'])[:90]}")
            if not ok:
                print(f"      Motivo del fallo: {reason}")
            passed += ok
            failed += not ok
        except Exception as exc:
            failed += 1
            print(f"[{i:02d}] ERROR — {description}: {exc}")

    print("=" * 60)
    print(f"Resultado: {passed}/{len(CASES)} pruebas exitosas, {failed} fallidas")
    return failed == 0


if __name__ == "__main__":
    sys.exit(0 if run() else 1)
