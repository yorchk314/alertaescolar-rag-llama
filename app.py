"""
app.py — AlertaEscolar, alerta temprana de riesgo académico
(árbol de decisión + RAG + Llama + WhatsApp).

Dos formas de uso:

A) Evaluar a un estudiante (POST /evaluar, formulario de /chat o EVALUAR en
   WhatsApp) o a un grupo completo (POST /evaluar-grupo o CSV en /chat). El
   árbol de decisión de modelo_riesgo.py clasifica el riesgo (bajo, medio o
   alto), explica qué reglas siguió y sugiere acciones de apoyo. Llama solo
   redacta la explicación; si el LLM falla, la evaluación se entrega igual.
   (El cuaderno original dejaba que Llama decidiera cuándo llamar al árbol
   con function calling; a veces no lo llamaba o no mostraba el nivel.)

B) Preguntas libres (POST /ask, chat de /chat o WhatsApp):
   1. Clave de API o token -> no se envía al LLM.
   2. CURP u otros datos personales -> no se procesan.
   3. Pedir usar la alerta como decisión (dar de baja, reprobar, castigar)
      -> se responde que es solo una señal de alerta, sin LLM.
   4. Saludo -> bienvenida.
   5. RAG sobre las guías; si no hay contexto y no es del tema -> "fuera de tema".

Además: GET /modelo (métricas y reglas del árbol), GET /evaluaciones
(historial sin datos personales), POST /whatsapp (Twilio) y GET/POST
/meta-whatsapp (Meta Cloud API).
"""

import os
import re
import hmac
import json
import hashlib
import urllib.error
import urllib.request
import time
import sqlite3
import logging
import unicodedata
from contextlib import asynccontextmanager
from datetime import datetime
from xml.sax.saxutils import escape

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field
from openai import OpenAI

from modelo_riesgo import NIVELES, NOMBRES, VARIABLES, ModeloRiesgo, formatear
from rag_utils import RAGIndex

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("alertaescolar")

# ---------------------------------------------------------------------------
# Configuración (variables de entorno)
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("DATA_DIR", "data")
DB_PATH = os.environ.get("DB_PATH", "evaluaciones.db")
# Calificación mínima aprobatoria para las señales de alerta (cámbiala según tu escuela).
APROBATORIA = float(os.environ.get("CALIFICACION_APROBATORIA", "7"))

# Cualquier proveedor con API compatible con OpenAI. Para cambiar de
# proveedor solo se cambian estas variables, no el código:
#   Colab + LoRA: LLM_BASE_URL=https://<dominio-ngrok>/v1  (colab_servidor_llama.ipynb)
#   Ollama local: LLM_BASE_URL=http://localhost:11434/v1   (LLM_API_KEY=ollama, LLM_MODEL=llama3.1:8b)
#   OpenRouter:   LLM_BASE_URL=https://openrouter.ai/api/v1
#   Hugging Face: LLM_BASE_URL=https://router.huggingface.co/v1
LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODELS = [
    m.strip()
    for m in os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile,llama-3.1-8b-instant").split(",")
    if m.strip()
]
LLM_TIMEOUT = float(os.environ.get("LLM_TIMEOUT", "12"))  # Twilio corta el webhook a los 15 s
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "500"))

META_TOKEN = os.environ.get("META_TOKEN")
META_PHONE_ID = os.environ.get("META_PHONE_ID")
META_VERIFY_TOKEN = os.environ.get("META_VERIFY_TOKEN")
META_APP_SECRET = os.environ.get("META_APP_SECRET")
META_API_URL = os.environ.get("META_API_URL", "https://graph.facebook.com/v23.0")

CONTACTO = "492 555 0303"

# Mismo prompt del sistema que el fine-tuning (colab_finetune_lora.ipynb).
SYSTEM_PROMPT = (
    "Eres AlertaEscolar, un asistente para el personal docente que explica un sistema de alerta "
    "temprana de riesgo académico basado en un árbol de decisión. Responde en español, de forma "
    "clara, breve y respetuosa. La clasificación de riesgo (bajo, medio o alto) es una señal de "
    "alerta para ofrecer apoyo, nunca una decisión final sobre el estudiante. No inventes datos, "
    "calificaciones ni métricas. Habla de los estudiantes sin etiquetarlos ni juzgarlos y no pidas "
    "datos personales como nombre completo, CURP o matrícula."
)
REGLAS = (
    "\nReglas obligatorias:\n"
    "1. Si hay CONTEXTO, úsalo como fuente principal. Si el dato no está, dilo; para dudas del "
    f"proyecto ofrece el WhatsApp {CONTACTO}.\n"
    "2. Si quieren evaluar a un estudiante, pide los 5 datos (promedio, asistencia, tareas "
    "entregadas, exámenes y materias reprobadas antes) o sugiere escribir EVALUAR.\n"
    "3. Sé conciso: máximo 8 líneas."
)
PROMPT_EXPLICAR = (
    "Eres AlertaEscolar. Te doy el RESULTADO de una evaluación ya calculada por un árbol de "
    "decisión. Explícalo a un docente en 3 a 5 líneas: qué significa el nivel, qué datos pesaron "
    "más y por dónde empezar a apoyar al estudiante. NO cambies el nivel ni inventes datos, y "
    "recuerda que es una señal de alerta, no una decisión sobre el estudiante."
)

MSG_SECRETO = (
    "🔐 Parece que tu mensaje incluye una clave de API, token o contraseña. Por seguridad NO lo "
    "envié al modelo. Revoca esa clave y genera una nueva. Vuelve a enviar tu pregunta sin la clave."
)
MSG_DATOS_PERSONALES = (
    "🔒 Tu mensaje parece incluir un CURP. Por privacidad no lo procesé. Para evaluar a un "
    "estudiante no se necesitan datos personales: usa un alias como \"Alumno 3\" y manda solo "
    "los 5 datos académicos."
)
MSG_NO_DECISION = (
    "⚖️ La clasificación de AlertaEscolar es solo una señal de alerta para ofrecer apoyo a tiempo. "
    "No debe usarse para reprobar, dar de baja, castigar ni exhibir a un estudiante: el modelo "
    "puede equivocarse y no conoce su contexto. Con un riesgo alto lo recomendable es platicar "
    "con el estudiante en privado, canalizarlo con su tutor y ofrecerle asesorías."
)
MSG_SALUDO = (
    "¡Hola! 👋 Soy AlertaEscolar. Ayudo al personal docente a detectar a tiempo a estudiantes que "
    "podrían reprobar, para ofrecerles apoyo. Escribe EVALUAR para revisar a un estudiante, o "
    "manda todo junto: promedio 6.5, asistencia 70, tareas 60, exámenes 6, reprobadas 2. "
    "Escribe MODELO para ver cómo funciona el árbol de decisión."
)
MSG_FUERA_DE_TEMA = (
    "No tengo información sobre eso: solo ayudo con la alerta temprana de riesgo académico "
    "(evaluar estudiantes, el árbol de decisión, CRISP-DM y cómo apoyar a un estudiante). "
    f"Escribe EVALUAR o tu duda. Para otras dudas escribe al WhatsApp {CONTACTO}."
)

PATRONES_SECRETOS = [
    r"\bsk-[A-Za-z0-9_-]{20,}", r"\bgsk_[A-Za-z0-9]{20,}", r"\bhf_[A-Za-z0-9]{20,}",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}", r"\bAKIA[0-9A-Z]{16}\b", r"\bAIza[0-9A-Za-z_-]{30,}",
    r"\bEAA[A-Za-z0-9]{40,}", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
]
PATRON_CURP = re.compile(r"\b[A-Z]{4}\d{6}[HMX][A-Z]{5}[A-Z0-9]\d\b", re.IGNORECASE)
PATRONES_DECISION = [
    r"\b(dar|doy|damos|dare|dan|dale)(lo|la|le|les)? de baja", r"\bbaja definitiva", r"\bexpuls", r"\breprobarl[oae]s?\b", r"(debo|puedo|deberia) reprobar a",
    r"\bcastig", r"\bsancion", r"\bsuspenderl[oa]s?\b", r"\bcorrer(lo|la)? de la escuela",
]
PALABRAS_TEMA = [
    "estudiante", "estudiantes", "alumno", "alumna", "alumnos", "riesgo", "reprobar", "reprobado",
    "reprobadas", "reprobada", "materia", "materias", "calificacion", "calificaciones", "promedio",
    "asistencia", "faltas", "tareas", "examen", "examenes", "tutor", "tutoria", "asesoria",
    "asesorias", "docente", "maestro", "maestra", "profesor", "grupo", "arbol", "modelo",
    "crisp", "crisp-dm", "clasificacion", "aprendizaje", "machine learning", "scikit", "variables",
    "datos", "apoyo", "desercion", "rendimiento", "escuela", "cuatrimestre", "semestre", "parcial",
]
PATRON_TEMA = re.compile(r"\b(" + "|".join(re.escape(p) for p in PALABRAS_TEMA) + r")\b")
SALUDOS = {"hola", "buenas", "buenos dias", "buenas tardes", "buenas noches", "hey", "que tal",
           "saludos", "hi", "hello", "menu", "ayuda", "inicio", "buen dia"}


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn").strip()


def tiene_secreto(texto: str) -> bool:
    return any(re.search(p, texto) for p in PATRONES_SECRETOS)


def tiene_curp(texto: str) -> bool:
    return bool(PATRON_CURP.search(texto))


def pide_decision(texto: str) -> bool:
    t = normalizar(texto)
    return any(re.search(p, t) for p in PATRONES_DECISION)


def es_saludo(texto: str) -> bool:
    return re.sub(r"[^a-z ]", "", normalizar(texto)).strip() in SALUDOS


def es_del_tema(texto: str) -> bool:
    return bool(PATRON_TEMA.search(normalizar(texto)))


# Lectura de los 5 datos en texto libre ("promedio 6.5, asistencia 70, ...").
PATRONES_DATOS = {
    "calificacion_promedio": r"promedio",
    "porcentaje_asistencia": r"asistencias?",
    "tareas_entregadas_pct": r"tareas?(?: entregadas)?",
    "calificacion_examenes": r"examen(?:es)?",
    "materias_reprobadas_prev": r"(?:materias )?reprobadas?(?: antes| anteriormente| previas)?",
}
NUM = r"(\d+(?:[.,]\d+)?)"


def a_numero(variable: str, texto: str) -> float | None:
    """Convierte un valor escrito por el usuario; acepta calificaciones en escala de 100."""
    try:
        v = float(texto.replace(",", ".").replace("%", "").strip())
    except ValueError:
        return None
    if variable in ("calificacion_promedio", "calificacion_examenes") and 10 < v <= 100:
        v = v / 10
    if variable == "materias_reprobadas_prev":
        v = int(v)
    return v


def leer_datos(texto: str) -> dict:
    t = normalizar(texto)
    datos = {}
    for var, patron in PATRONES_DATOS.items():
        m = re.search(r"\b" + patron + r"\b[^0-9]{0,15}?" + NUM, t)
        if m:
            v = a_numero(var, m.group(1))
            if v is not None:
                datos[var] = v
    return datos


def fuera_de_rango(datos: dict) -> list[str]:
    errores = []
    for var in ("calificacion_promedio", "calificacion_examenes"):
        if var in datos and not 0 <= datos[var] <= 10:
            errores.append(f"{NOMBRES[var]} debe estar entre 0 y 10")
    for var in ("porcentaje_asistencia", "tareas_entregadas_pct"):
        if var in datos and not 0 <= datos[var] <= 100:
            errores.append(f"{NOMBRES[var]} debe estar entre 0 y 100")
    if "materias_reprobadas_prev" in datos and not 0 <= datos["materias_reprobadas_prev"] <= 30:
        errores.append("Materias reprobadas debe estar entre 0 y 30")
    return errores


# ---------------------------------------------------------------------------
# Historial (SQLite) — sin alias ni teléfono
# ---------------------------------------------------------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            """CREATE TABLE IF NOT EXISTS evaluaciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                canal TEXT NOT NULL,
                calificacion_promedio REAL, porcentaje_asistencia REAL, tareas_entregadas_pct REAL,
                calificacion_examenes REAL, materias_reprobadas_prev INTEGER,
                nivel TEXT NOT NULL, certeza REAL,
                creada TEXT NOT NULL
            )"""
        )


def guardar_evaluaciones(canal: str, filas: list[tuple[dict, dict]]) -> list[int]:
    ids = []
    with sqlite3.connect(DB_PATH) as con:
        for datos, r in filas:
            cur = con.execute(
                "INSERT INTO evaluaciones (canal, calificacion_promedio, porcentaje_asistencia, "
                "tareas_entregadas_pct, calificacion_examenes, materias_reprobadas_prev, nivel, certeza, creada) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (canal, *[datos[v] for v in VARIABLES], r["nivel"], r["certeza"],
                 datetime.now().isoformat(timespec="seconds")),
            )
            ids.append(cur.lastrowid)
    return ids


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
rag_index: RAGIndex | None = None
modelo: ModeloRiesgo | None = None
llm_client: OpenAI | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global rag_index, modelo, llm_client
    modelo = ModeloRiesgo(os.path.join(DATA_DIR, "estudiantes_sinteticos.csv"), aprobatoria=APROBATORIA)
    logger.info(f"Árbol entrenado: profundidad {modelo.metricas['profundidad_elegida']}, "
                f"exactitud de prueba {modelo.metricas['exactitud_prueba']}.")
    rag_index = RAGIndex(DATA_DIR)
    logger.info(f"RAG listo con {len(rag_index.chunks)} fragmentos.")
    init_db()
    if LLM_API_KEY:
        llm_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=LLM_TIMEOUT, max_retries=0)
        logger.info(f"LLM configurado: {LLM_BASE_URL} -> {LLM_MODELS}")
    else:
        logger.warning("LLM_API_KEY no configurada: /ask fallará en preguntas que requieran al LLM; "
                       "/evaluar funciona sin explicación del LLM.")
    yield


app = FastAPI(
    title="AlertaEscolar — Alerta temprana de riesgo académico (árbol de decisión + Llama)",
    description="Clasifica el riesgo de reprobar (bajo, medio o alto) como señal de alerta para el personal docente.",
    version="1.0.0",
    lifespan=lifespan,
)


class Estudiante(BaseModel):
    alias: str | None = Field(None, max_length=40, description="Alias sin datos personales, ej. 'Alumno 3'")
    calificacion_promedio: float = Field(..., ge=0, le=10, examples=[6.5])
    porcentaje_asistencia: float = Field(..., ge=0, le=100, examples=[70])
    tareas_entregadas_pct: float = Field(..., ge=0, le=100, examples=[60])
    calificacion_examenes: float = Field(..., ge=0, le=10, examples=[6.0])
    materias_reprobadas_prev: int = Field(..., ge=0, le=30, examples=[2])


class EvaluarRequest(Estudiante):
    explicar: bool = Field(True, description="Pedir a Llama una explicación para el docente")


class GrupoRequest(BaseModel):
    estudiantes: list[Estudiante] = Field(..., min_length=1, max_length=500)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    temperature: float = Field(0.2, ge=0.0, le=0.8)


class AskResponse(BaseModel):
    answer: str
    found_context: bool
    blocked: bool
    sources: list[str]
    model: str | None
    latency_seconds: float


def llamar_llm(system_prompt: str, user_prompt: str, temperature: float) -> tuple[str, str]:
    """Llama a Llama probando los modelos en orden. Devuelve (respuesta, modelo)."""
    if llm_client is None:
        raise HTTPException(status_code=500, detail="LLM_API_KEY no configurada.")
    last_error = None
    for model in LLM_MODELS:
        try:
            completion = llm_client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system_prompt},
                          {"role": "user", "content": user_prompt}],
                temperature=temperature,
                max_tokens=LLM_MAX_TOKENS,
            )
            answer = (completion.choices[0].message.content or "").strip()
            if answer:
                return answer, model
            last_error = "respuesta vacía"
        except Exception as exc:
            logger.warning(f"Modelo '{model}' falló: {type(exc).__name__}: {exc}")
            last_error = exc
    raise HTTPException(status_code=502, detail=f"Error al generar la respuesta: {last_error}")


def responder(question: str, temperature: float = 0.2) -> AskResponse:
    """Lógica común de /ask, /chat y WhatsApp para preguntas libres."""
    start = time.time()
    question = question.strip()

    def salida(answer, found, blocked=False, sources=None, model=None):
        return AskResponse(answer=answer, found_context=found, blocked=blocked, sources=sources or [],
                           model=model, latency_seconds=round(time.time() - start, 3))

    if tiene_secreto(question):
        return salida(MSG_SECRETO, False, blocked=True)
    if tiene_curp(question):
        return salida(MSG_DATOS_PERSONALES, False, blocked=True, sources=["etica_y_privacidad.txt"])
    if pide_decision(question):
        return salida(MSG_NO_DECISION, False, blocked=True, sources=["guia_apoyo_docente.txt"])
    if es_saludo(question):
        return salida(MSG_SALUDO, False)

    result = rag_index.search(question)
    if not result["found"] and not es_del_tema(question):
        return salida(MSG_FUERA_DE_TEMA, False)

    user_prompt = (f"CONTEXTO:\n{result['context']}\n\nPREGUNTA DEL USUARIO:\n{question}"
                   if result["context"] else question)
    answer, model = llamar_llm(SYSTEM_PROMPT + REGLAS, user_prompt, temperature)
    return salida(answer, result["found"], sources=result["sources"], model=model)


def ejecutar_evaluacion(datos: dict, alias: str | None, explicar: bool, canal: str) -> dict:
    start = time.time()
    r = modelo.evaluar(datos)
    r["alias"] = alias
    r["datos"] = {v: datos[v] for v in VARIABLES}
    r["texto"] = formatear(datos, r, alias)
    r["explicacion"], r["model"] = None, None
    if explicar and llm_client is not None:
        resumen = {k: r[k] for k in ("nivel", "certeza", "reglas_del_arbol", "acciones_sugeridas")}
        resumen["datos"] = {NOMBRES[v]: datos[v] for v in VARIABLES}
        resumen["senales_de_alerta"] = [s["detalle"] for s in r["senales_de_alerta"]]
        try:
            r["explicacion"], r["model"] = llamar_llm(
                PROMPT_EXPLICAR, "RESULTADO:\n" + json.dumps(resumen, ensure_ascii=False), 0.2)
        except HTTPException:
            logger.warning("No se pudo obtener la explicación del LLM; se entrega la evaluación sin ella.")
    r["id"] = guardar_evaluaciones(canal, [(datos, r)])[0]
    r["latency_seconds"] = round(time.time() - start, 3)
    return r


@app.get("/")
def root():
    return {
        "message": "AlertaEscolar — alerta temprana de riesgo académico. Usa POST /evaluar, "
                   "POST /evaluar-grupo, POST /ask o abre /chat",
        "docs": "/docs",
        "chat": "/chat",
    }


PAGINA_CHAT = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AlertaEscolar — Alerta temprana de riesgo académico</title>
<style>
:root{--fondo:#0f1222;--panel:#171b33;--borde:#2c3257;--texto:#e5e7f0;--suave:#9aa0bd;--acento:#f59e0b}
*{box-sizing:border-box}body{margin:0;font-family:Inter,system-ui,sans-serif;background:var(--fondo);color:var(--texto)}
header{background:linear-gradient(135deg,#3b2a05 0%,#78350f 45%,#0f1222 100%);padding:20px 24px;border-bottom:1px solid rgba(245,158,11,.3)}
header h1{margin:0;font-size:1.5rem}header p{margin:6px 0 0;color:#e2d6c0;font-size:.95rem}
main{display:grid;grid-template-columns:320px 1fr;gap:16px;max-width:1150px;margin:16px auto;padding:0 16px}
aside,.chat{background:var(--panel);border:1px solid var(--borde);border-radius:14px;padding:16px}
aside h2{font-size:1rem;margin:0 0 4px}aside h2.sep{margin-top:18px;padding-top:12px;border-top:1px solid var(--borde)}
label{display:block;font-size:.8rem;color:var(--suave);margin:9px 0 3px}
input,textarea,button{width:100%;font:inherit}
input,textarea{background:var(--fondo);color:var(--texto);border:1px solid var(--borde);border-radius:8px;padding:7px}
.fila{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button{background:var(--acento);color:#1c1303;font-weight:600;border:0;border-radius:8px;padding:10px;cursor:pointer;margin-top:12px}
button.sec{background:transparent;border:1px solid var(--borde);color:var(--texto);font-weight:400}
.nota{font-size:.75rem;color:var(--suave);margin-top:6px}
#mensajes{height:62vh;overflow-y:auto;display:flex;flex-direction:column;gap:10px;padding-bottom:8px}
.msg{padding:10px 12px;border-radius:10px;max-width:92%;white-space:pre-wrap;line-height:1.45}
.yo{align-self:flex-end;background:#78350f}.bot{align-self:flex-start;background:#11142a;border:1px solid var(--borde)}
table{border-collapse:collapse;width:100%;font-size:.85rem;white-space:normal}td,th{border:1px solid var(--borde);padding:4px 6px;text-align:left}
.meta{font-size:.75rem;color:var(--suave);margin-top:4px}
form.preg{display:flex;gap:8px;align-items:flex-end}form.preg textarea{flex:1;min-height:52px}form.preg button{width:auto;padding:10px 18px;margin:0}
@media (max-width:820px){main{grid-template-columns:1fr}#mensajes{height:50vh}}
</style></head><body>
<header><h1>🎓 AlertaEscolar — Alerta temprana de riesgo académico</h1>
<p>Árbol de decisión + Llama • Riesgo bajo, medio o alto • Una señal para apoyar a tiempo, no una decisión sobre el estudiante</p></header>
<main>
<aside>
<h2>Evaluar a un estudiante</h2>
<label for="alias">Alias (sin nombre ni matrícula)</label><input id="alias" placeholder="Alumno 3">
<div class="fila"><div><label for="prom">Promedio (0-10)</label><input id="prom" type="number" step="0.1" min="0" max="10"></div>
<div><label for="exam">Exámenes (0-10)</label><input id="exam" type="number" step="0.1" min="0" max="10"></div></div>
<div class="fila"><div><label for="asis">Asistencia (%)</label><input id="asis" type="number" min="0" max="100"></div>
<div><label for="tareas">Tareas entregadas (%)</label><input id="tareas" type="number" min="0" max="100"></div></div>
<label for="reprob">Materias reprobadas antes</label><input id="reprob" type="number" min="0" max="30" value="0">
<button id="evaluar">📋 Evaluar</button>
<h2 class="sep">Evaluar a un grupo (CSV)</h2>
<input id="csv" type="file" accept=".csv">
<div class="nota">Columnas: alias, calificacion_promedio, porcentaje_asistencia, tareas_entregadas_pct, calificacion_examenes, materias_reprobadas_prev</div>
<button class="sec" id="limpiar">🗑️ Limpiar conversación</button>
</aside>
<section class="chat">
<div id="mensajes"><div class="msg bot">👋 ¡Hola! Llena los datos de un estudiante, carga el CSV de tu grupo o pregúntame, por ejemplo, "¿qué hago con un estudiante en riesgo alto?".</div></div>
<form class="preg" id="f"><textarea id="q" placeholder="Escribe tu pregunta... (Enter para enviar)"></textarea><button>Enviar ➤</button></form>
</section>
</main>
<script>
const $=s=>document.querySelector(s), box=$('#mensajes');
const CAMPOS=['calificacion_promedio','porcentaje_asistencia','tareas_entregadas_pct','calificacion_examenes','materias_reprobadas_prev'];
const ICONO={'Riesgo bajo':'🟢','Riesgo medio':'🟡','Riesgo alto':'🔴'};
$('#limpiar').onclick=()=>{box.innerHTML='';};
function esc(t){return String(t).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function agregar(html,cls){const d=document.createElement('div');d.className='msg '+cls;d.innerHTML=html;box.appendChild(d);box.scrollTop=box.scrollHeight;return d;}
function errorTxt(j,r){return '❌ '+(j.detail?(Array.isArray(j.detail)?j.detail.map(e=>e.loc.slice(-1)[0]+': '+e.msg).join('; '):j.detail):r.status);}
$('#q').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();$('#f').requestSubmit();}});
$('#f').onsubmit=async e=>{
  e.preventDefault();const q=$('#q').value.trim();if(!q)return;$('#q').value='';
  agregar(esc(q),'yo');const d=agregar('Pensando…','bot');
  try{const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
    const j=await r.json();if(!r.ok){d.textContent=errorTxt(j,r);return;}
    d.innerHTML=esc(j.answer)+'<div class="meta">'+(j.sources.length?'Fuentes: '+j.sources.join(', ')+' • ':'')+(j.model||'sin LLM')+' • '+j.latency_seconds+' s</div>';
  }catch(err){d.textContent='❌ Error de red: '+err;}
};
$('#evaluar').onclick=async()=>{
  const ids=['#prom','#asis','#tareas','#exam','#reprob'];
  if(ids.some(i=>$(i).value==='')){agregar('Llena los 5 datos del estudiante.','bot');return;}
  const body={alias:$('#alias').value.trim()||null};
  CAMPOS.forEach((c,i)=>body[c]=Number($(ids[i]).value));
  agregar(esc('Evaluar '+(body.alias||'estudiante')+': '+ids.map(i=>$(i).value).join(' / ')),'yo');
  const d=agregar('Evaluando…','bot');
  try{const r=await fetch('/evaluar',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    const j=await r.json();if(!r.ok){d.textContent=errorTxt(j,r);return;}
    d.innerHTML=esc(j.texto)+(j.explicacion?'\\n\\n💬 '+esc(j.explicacion):'')+'<div class="meta">Evaluación #'+j.id+' • '+(j.model||'sin LLM')+' • '+j.latency_seconds+' s</div>';
  }catch(err){d.textContent='❌ Error de red: '+err;}
  box.scrollTop=box.scrollHeight;
};
$('#csv').onchange=async e=>{
  const f=e.target.files[0];if(!f)return;const txt=await f.text();e.target.value='';
  const lineas=txt.trim().split(/\\r?\\n/);const sep=lineas[0].includes(';')?';':',';
  const cab=lineas[0].split(sep).map(s=>s.trim().toLowerCase());
  const faltan=CAMPOS.filter(c=>!cab.includes(c));
  if(faltan.length){agregar('❌ Al CSV le faltan columnas: '+faltan.join(', '),'bot');return;}
  const estudiantes=lineas.slice(1).filter(l=>l.trim()).map((l,i)=>{const v=l.split(sep);const o={alias:(v[cab.indexOf('alias')]||'Estudiante '+(i+1)).trim()};
    CAMPOS.forEach(c=>o[c]=Number(String(v[cab.indexOf(c)]).replace(',','.')));return o;});
  agregar(esc('Evaluar grupo: '+f.name+' ('+estudiantes.length+' estudiantes)'),'yo');
  const d=agregar('Evaluando grupo…','bot');
  try{const r=await fetch('/evaluar-grupo',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({estudiantes})});
    const j=await r.json();if(!r.ok){d.textContent=errorTxt(j,r);return;}
    let h='<b>Resumen:</b> '+Object.entries(j.resumen).map(([k,v])=>ICONO[k]+' '+k+': '+v).join(' • ')+'<table><tr><th>Alias</th><th>Nivel</th><th>Certeza</th><th>Señales</th></tr>';
    for(const e of j.resultados){h+='<tr><td>'+esc(e.alias||'')+'</td><td>'+ICONO[e.nivel]+' '+esc(e.nivel)+'</td><td>'+Math.round(e.certeza*100)+'%</td><td>'+esc(e.senales.join('; ')||'—')+'</td></tr>';}
    d.innerHTML=h+'</table><div class="meta">'+esc(j.aviso)+'</div>';
  }catch(err){d.textContent='❌ Error de red: '+err;}
  box.scrollTop=box.scrollHeight;
};
</script></body></html>"""


@app.get("/chat", response_class=HTMLResponse, include_in_schema=False)
def chat():
    return PAGINA_CHAT


PAGINA_PRIVACIDAD = """<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Política de privacidad — AlertaEscolar</title>
<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:2rem auto;padding:0 1rem;line-height:1.6;color:#222}
h1{font-size:1.5rem}h2{font-size:1.1rem;margin-top:1.5rem}</style></head><body>
<h1>Política de privacidad</h1>
<p><b>AlertaEscolar</b> es un proyecto escolar (UTZAC). El servicio es solo una demostración académica.</p>
<h2>Qué datos se reciben</h2>
<p>Cuando escribes al asistente por WhatsApp recibimos tu número de teléfono y el texto de tus mensajes. Para
evaluar a un estudiante solo se piden cinco datos académicos (promedio, asistencia, tareas entregadas, exámenes y
materias reprobadas antes). No se piden nombres, CURP ni matrículas; si un mensaje incluye un CURP, no se procesa.</p>
<h2>Para qué se usan</h2>
<p>Solo para calcular la alerta de riesgo y responder tus preguntas. El resultado y el texto de las preguntas se
envían a un modelo de lenguaje (Llama) para redactar la explicación. No se venden ni se comparten datos.</p>
<h2>Cuánto tiempo se guardan</h2>
<p>El historial guarda los cinco datos académicos y el nivel, sin alias ni número de teléfono, en una base de datos
temporal que se borra cada vez que el servidor se reinicia.</p>
<h2>Uso responsable</h2>
<p>La clasificación es una señal de alerta para ofrecer apoyo, no una decisión sobre el estudiante.</p>
</body></html>"""


@app.get("/privacidad", response_class=HTMLResponse, include_in_schema=False)
def privacidad():
    """Sirve privacidad.html (junto a app.py); si no existe, usa el texto básico."""
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "privacidad.html")
    try:
        with open(ruta, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return PAGINA_PRIVACIDAD


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_loaded": len(rag_index.chunks) if rag_index else 0,
        "modelo_entrenado": modelo is not None,
        "exactitud_prueba": modelo.metricas["exactitud_prueba"] if modelo else None,
        "llm_configured": llm_client is not None,
        "llm_provider": LLM_BASE_URL,
        "models": LLM_MODELS,
        "meta_configured": bool(META_TOKEN and META_PHONE_ID and META_VERIFY_TOKEN),
    }


@app.post("/evaluar")
def evaluar(payload: EvaluarRequest):
    if modelo is None:
        raise HTTPException(status_code=503, detail="El modelo aún no está listo.")
    if payload.alias and tiene_curp(payload.alias):
        raise HTTPException(status_code=422, detail="El alias no debe contener datos personales (CURP).")
    return ejecutar_evaluacion(payload.model_dump(), payload.alias, payload.explicar, "api")


@app.post("/evaluar-grupo")
def evaluar_grupo(payload: GrupoRequest):
    """Evalúa a todo un grupo y lo ordena de mayor a menor riesgo (sin llamar al LLM)."""
    if modelo is None:
        raise HTTPException(status_code=503, detail="El modelo aún no está listo.")
    filas = []
    for e in payload.estudiantes:
        datos = e.model_dump()
        filas.append((datos, modelo.evaluar(datos)))
    guardar_evaluaciones("grupo", filas)
    resultados = [{
        "alias": d["alias"], "nivel": r["nivel"], "certeza": r["certeza"],
        "senales": [s["detalle"] for s in r["senales_de_alerta"]],
        "acciones_sugeridas": r["acciones_sugeridas"],
    } for d, r in filas]
    orden = {n: i for i, n in enumerate(reversed(NIVELES))}  # alto, medio, bajo
    resultados.sort(key=lambda x: (orden[x["nivel"]], -x["certeza"]))
    return {
        "total": len(resultados),
        "resumen": {n: sum(1 for x in resultados if x["nivel"] == n) for n in reversed(NIVELES)},
        "resultados": resultados,
        "aviso": filas[0][1]["aviso"],
    }


@app.get("/modelo")
def info_modelo():
    return {**modelo.metricas, "calificacion_aprobatoria": APROBATORIA,
            "reglas_del_arbol": modelo.reglas_texto,
            "nota": "Entrenado con datos sintéticos (generar_datos.py); reentrénalo con datos reales anonimizados antes de usarlo."}


@app.get("/evaluaciones")
def listar_evaluaciones():
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row
        filas = con.execute("SELECT * FROM evaluaciones ORDER BY id DESC LIMIT 100").fetchall()
    return [dict(f) for f in filas]


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    if rag_index is None:
        raise HTTPException(status_code=503, detail="El índice RAG aún no está listo.")
    return responder(payload.question, payload.temperature)


# ---------------------------------------------------------------------------
# WhatsApp (lógica común de Twilio y Meta)
# ---------------------------------------------------------------------------
sesiones: dict[str, dict] = {}  # EVALUAR paso a paso, en memoria

PREGUNTAS = {
    "calificacion_promedio": "1️⃣ ¿Cuál es su calificación promedio? (0 a 10, ej. 7.5)",
    "porcentaje_asistencia": "2️⃣ ¿Qué porcentaje de asistencia tiene? (0 a 100, ej. 85)",
    "tareas_entregadas_pct": "3️⃣ ¿Qué porcentaje de tareas ha entregado? (0 a 100, ej. 70)",
    "calificacion_examenes": "4️⃣ ¿Cuál es su calificación en exámenes? (0 a 10, ej. 6.8)",
    "materias_reprobadas_prev": "5️⃣ ¿Cuántas materias ha reprobado antes? (ej. 0, 1, 2)",
}


def texto_modelo() -> str:
    m = modelo.metricas
    imp = sorted(m["importancia_variables"].items(), key=lambda x: -x[1])
    return (
        "🌳 Árbol de decisión (scikit-learn), entrenado con "
        f"{m['datos_entrenamiento']} estudiantes sintéticos y evaluado con {m['datos_prueba']} que no vio.\n"
        f"• Profundidad: {m['profundidad_elegida']} ({m['hojas']} hojas)\n"
        f"• Exactitud en prueba: {m['exactitud_prueba']:.0%}\n"
        f"• Detecta al {m['recall_por_nivel']['Riesgo alto']:.0%} de los casos de riesgo alto\n"
        "• Variables que más pesan: " + ", ".join(f"{k} ({v:.0%})" for k, v in imp[:3]) + "\n"
        "Es una señal de alerta, no una decisión sobre el estudiante."
    )


def evaluar_whatsapp(datos: dict) -> str:
    r = ejecutar_evaluacion(datos, None, True, "whatsapp")
    extra = f"\n\n💬 {r['explicacion']}" if r.get("explicacion") else ""
    return r["texto"] + extra


def flujo_evaluar(numero: str, texto: str) -> str | None:
    """EVALUAR pide los 5 datos uno por uno. Devuelve None si no aplica."""
    t = normalizar(texto)
    sesion = sesiones.get(numero)
    if t in {"evaluar", "evalua", "evaluar alumno", "evaluar estudiante", "nueva evaluacion"}:
        sesiones[numero] = {"datos": {}}
        return ("📋 Vamos a evaluar a un estudiante (escribe SALIR para cancelar). "
                "No necesito su nombre.\n" + PREGUNTAS[VARIABLES[0]])
    if sesion is None:
        return None
    if t in {"salir", "cancelar"}:
        sesiones.pop(numero, None)
        return "Evaluación cancelada. Escribe EVALUAR cuando quieras empezar de nuevo."

    var = next(v for v in VARIABLES if v not in sesion["datos"])
    m = re.search(NUM, t)
    valor = a_numero(var, m.group(1)) if m else None
    if valor is None or fuera_de_rango({var: valor}):
        return "No entendí el dato. " + PREGUNTAS[var]
    sesion["datos"][var] = valor
    faltan = [v for v in VARIABLES if v not in sesion["datos"]]
    if faltan:
        return PREGUNTAS[faltan[0]]
    sesiones.pop(numero, None)
    return evaluar_whatsapp(sesion["datos"]) + "\n\nEscribe EVALUAR para revisar a otro estudiante."


def evaluar_en_una_linea(texto: str) -> str | None:
    """'promedio 6.5, asistencia 70, tareas 60, exámenes 6, reprobadas 2' -> evaluación."""
    datos = leer_datos(texto)
    if len(datos) < 3:
        return None
    errores = fuera_de_rango(datos)
    if errores:
        return "⚠️ " + "; ".join(errores) + "."
    faltan = [v for v in VARIABLES if v not in datos]
    if faltan:
        return ("Me faltan estos datos: " + ", ".join(NOMBRES[v] for v in faltan)
                + ". Mándalos todos juntos o escribe EVALUAR.")
    return evaluar_whatsapp(datos)


def twiml(mensaje: str) -> Response:
    mensaje = mensaje if len(mensaje) <= 1500 else mensaje[:1500] + "…"  # límite de Twilio: 1600
    xml = f'<?xml version="1.0" encoding="UTF-8"?><Response><Message>{escape(mensaje)}</Message></Response>'
    return Response(content=xml, media_type="application/xml")


def procesar_mensaje(numero: str, texto: str) -> str:
    """Lógica común de WhatsApp (Twilio y Meta)."""
    if not texto:
        return MSG_SALUDO
    if tiene_secreto(texto):
        return MSG_SECRETO
    if tiene_curp(texto):
        return MSG_DATOS_PERSONALES
    if pide_decision(texto):
        return MSG_NO_DECISION

    respuesta = flujo_evaluar(numero, texto)
    if respuesta is None and normalizar(texto) in {"modelo", "arbol", "como funciona"}:
        respuesta = texto_modelo()
    if respuesta is None:
        respuesta = evaluar_en_una_linea(texto)
    if respuesta is None:
        try:
            respuesta = responder(texto).answer
        except HTTPException:
            respuesta = ("Tuve un problema técnico para responder. Intenta de nuevo en un momento "
                         f"o escribe al {CONTACTO}.")
    return respuesta


@app.post("/whatsapp")
async def whatsapp(request: Request):
    form = await request.form()
    texto = str(form.get("Body", "")).strip()
    numero = str(form.get("From", "desconocido"))
    logger.info(f"WhatsApp (Twilio) de {numero}: {len(texto)} caracteres")
    return twiml(procesar_mensaje(numero, texto))


# ---------------------------------------------------------------------------
# WhatsApp (Meta Cloud API)
# ---------------------------------------------------------------------------
# Meta manda JSON, verifica el webhook con un GET y la respuesta se envía con
# otra petición a la Graph API: contestamos 200 de inmediato y respondemos en
# segundo plano.
mensajes_vistos: set[str] = set()


def numero_para_enviar(wa_id: str) -> str:
    """Los celulares de México llegan como 521XXXXXXXXXX, pero Meta solo acepta 52XXXXXXXXXX."""
    if wa_id.startswith("521") and len(wa_id) == 13:
        return "52" + wa_id[3:]
    return wa_id


def enviar_meta(numero: str, mensaje: str) -> None:
    if not (META_TOKEN and META_PHONE_ID):
        logger.error("META_TOKEN o META_PHONE_ID no configurados: no se puede responder por Meta.")
        return
    cuerpo = json.dumps({"messaging_product": "whatsapp", "to": numero, "type": "text",
                         "text": {"body": mensaje[:4000]}}).encode("utf-8")
    peticion = urllib.request.Request(
        f"{META_API_URL}/{META_PHONE_ID}/messages", data=cuerpo, method="POST",
        headers={"Authorization": f"Bearer {META_TOKEN}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(peticion, timeout=15) as r:
            r.read()
    except urllib.error.HTTPError as exc:
        logger.error(f"Meta rechazó el mensaje ({exc.code}): {exc.read().decode('utf-8', 'replace')[:500]}")
    except Exception as exc:
        logger.error(f"No se pudo enviar el mensaje a Meta: {type(exc).__name__}: {exc}")


def atender_meta(wa_id: str, texto: str | None) -> None:
    numero = numero_para_enviar(wa_id)
    if texto is None:
        respuesta = "Por ahora solo puedo leer mensajes de texto. Escribe EVALUAR o tu pregunta."
    else:
        respuesta = procesar_mensaje(f"+{numero}", texto.strip())
    enviar_meta(numero, respuesta)


@app.get("/meta-whatsapp")
def meta_verificar(request: Request):
    p = request.query_params
    token = p.get("hub.verify_token", "")
    if (META_VERIFY_TOKEN and p.get("hub.mode") == "subscribe"
            and hmac.compare_digest(token.encode(), META_VERIFY_TOKEN.encode())):
        return PlainTextResponse(p.get("hub.challenge", ""))
    raise HTTPException(status_code=403, detail="Token de verificación inválido.")


@app.post("/meta-whatsapp")
async def meta_whatsapp(request: Request, background: BackgroundTasks):
    cuerpo = await request.body()
    if META_APP_SECRET:
        firma = request.headers.get("X-Hub-Signature-256", "")
        esperada = "sha256=" + hmac.new(META_APP_SECRET.encode(), cuerpo, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(firma.encode(), esperada.encode()):
            raise HTTPException(status_code=403, detail="Firma inválida.")
    try:
        data = json.loads(cuerpo)
    except ValueError:
        raise HTTPException(status_code=400, detail="JSON inválido.")
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="JSON inválido.")

    for entry in data.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []):
                msg_id = msg.get("id")
                if not msg_id or msg_id in mensajes_vistos:
                    continue
                if len(mensajes_vistos) > 1000:
                    mensajes_vistos.clear()
                mensajes_vistos.add(msg_id)
                wa_id = str(msg.get("from", ""))
                texto = msg.get("text", {}).get("body", "") if msg.get("type") == "text" else None
                logger.info(f"WhatsApp (Meta) de {wa_id}: {len(texto or '')} caracteres")
                background.add_task(atender_meta, wa_id, texto)
    return {"status": "ok"}
