# AlertaEscolar — Alerta temprana de riesgo académico (árbol de decisión + Llama + RAG + WhatsApp)

Sistema de aprendizaje automático que ayuda al personal docente a detectar
con anticipación qué estudiantes podrían reprobar una materia. Un **árbol de
decisión** analiza cinco datos (calificación promedio, asistencia, tareas
entregadas, exámenes y materias reprobadas antes) y clasifica el riesgo como
**bajo, medio o alto**. Cada resultado explica qué reglas del árbol llevaron a
la decisión, qué señales de alerta hay y qué apoyo conviene ofrecer.

> **La clasificación es una señal de alerta, no una decisión final sobre el
> estudiante.** El sistema lo repite en cada resultado y se niega a usarse
> para reprobar, dar de baja o castigar.

Funciona en una página web (un estudiante o un grupo completo por CSV) y por
WhatsApp (Meta Cloud API o Twilio). Llama explica los resultados y responde
dudas sobre el sistema con RAG.

> AlertaEscolar es un proyecto escolar. El árbol se entrenó con **datos
> sintéticos** (ningún estudiante real). El teléfono de contacto es de ejemplo.

Parte del cuaderno `frfrf.ipynb` (Ollama + Llama Stack en Colab, árbol con 10
estudiantes y function calling por WhatsApp) y lo convierte en un pipeline
completo y desplegable, con la misma estructura que los proyectos CodeAI Pro y
AnalistaPC.

## Etapas del pipeline y dónde vive cada una

| Etapa | Dónde | Archivo |
|---|---|---|
| Preparación de datos (árbol) | Local | `generar_datos.py` → `data/estudiantes_sinteticos.csv` |
| Modelado y evaluación del árbol (CRISP-DM) | Servidor, al arrancar | `modelo_riesgo.py` (`GET /modelo`) |
| Preparación de datos (LLM) | Colab | `colab_finetune_lora.ipynb` (sección 3) |
| Fine-tuning (LoRA) | Colab (GPU T4 gratis) | `colab_finetune_lora.ipynb` (secciones 4-6) |
| Evaluación de salidas del LLM | Colab | `colab_finetune_lora.ipynb` (sección 7) |
| Servir el modelo con LoRA | Colab + ngrok | `colab_servidor_llama.ipynb` |
| RAG (búsqueda TF-IDF) | Servidor | `rag_utils.py` |
| Endpoints (API) y página de chat | Servidor | `app.py` |
| Canal WhatsApp | Servidor + Meta (o Twilio) | `app.py` (`/meta-whatsapp`, `/whatsapp`) |
| Despliegue | Render (Docker) | `Dockerfile` |
| Testing end-to-end | Local o contra Render | `test_e2e.py` |

## Decisiones de arquitectura

**El árbol decide, Llama explica.** En el cuaderno original Llama decidía, con
function calling, cuándo llamar al árbol. En su propia prueba la respuesta no
mostraba el nivel de riesgo y la pregunta sobre CRISP-DM salió vacía. Aquí la
evaluación no pasa por el LLM: `POST /evaluar`, el formulario y `EVALUAR` en
WhatsApp llaman directo al árbol. Los datos en texto libre ("promedio 6.5,
asistencia 70, ...") se leen con expresiones regulares. Llama solo redacta la
explicación (`explicacion`); si falla, la evaluación sale igual.

**Más datos para poder evaluar el modelo.** Con 10 estudiantes no se puede
medir nada. `generar_datos.py` crea 600 estudiantes sintéticos con semilla fija
(más los 10 originales). La etiqueta se calcula con una regla de puntos
documentada (ver `data/metodologia_crisp_dm.txt`) y a un 5 % se le cambia el
nivel para simular ruido. **Para usarlo en una escuela hay que reentrenarlo con
datos históricos reales, anonimizados y con autorización.**

**Modelado con CRISP-DM** (`modelo_riesgo.py`):
- 80 % entrenamiento / 20 % prueba, estratificado.
- Profundidad de 3 a 8 elegida con validación cruzada de 5 particiones;
  `min_samples_leaf=3` para no memorizar.
- Se entrena al arrancar (menos de 1 s), así no hay archivos `.pkl` atados a
  una versión de scikit-learn.

Resultados actuales (datos sintéticos):

| Métrica | Valor |
|---|---|
| Profundidad elegida / hojas | 5 / 23 |
| Exactitud en validación cruzada | 0.80 |
| Exactitud en prueba (122 estudiantes) | 0.82 |
| Recall riesgo bajo / medio / alto | 0.88 / 0.73 / 0.85 |
| Variables más importantes | Promedio (0.61), asistencia (0.17), exámenes (0.10) |

En la matriz de confusión ningún riesgo alto se clasificó como bajo ni al
revés. Todo se consulta en `GET /modelo`, junto con las reglas completas del
árbol.

**Resultados que se pueden explicar.** Cada evaluación trae:
- `reglas_del_arbol`: el camino que siguió el estudiante, simplificado (por
  ejemplo "Calificación promedio ≤ 6.6; Asistencia ≤ 79.5 %").
- `probabilidades` y `certeza` (la proporción en la hoja del árbol).
- `senales_de_alerta`: reglas fijas y fáciles de entender (asistencia menor a
  80 %, tareas menores a 70 %, exámenes o promedio menores a la calificación
  aprobatoria, 2 o más materias reprobadas), cada una con una sugerencia.
- `acciones_sugeridas` según el nivel y el `aviso` de que es una alerta.

La calificación aprobatoria se cambia con `CALIFICACION_APROBATORIA` (por
defecto 7).

**Reglas antes del LLM.** Sin pasar por el modelo:
- Clave de API o token → no se envía.
- CURP → no se procesa y se pide usar un alias.
- Pedir que la alerta decida ("¿lo doy de baja?", "quiero reprobarlo",
  "castigarlo") → se responde que es solo una señal de alerta.
- Pregunta fuera del tema → mensaje de fuera de tema.

**Privacidad.** No se piden nombres; el alias es opcional. El historial
(`evaluaciones.db`) guarda solo los cinco datos y el nivel, sin alias ni
teléfono. Los logs registran solo la longitud de los mensajes.

**Proveedor de Llama intercambiable** (cliente compatible con OpenAI):

| Proveedor | `LLM_BASE_URL` | `LLM_MODEL` (ejemplo) |
|---|---|---|
| Colab + LoRA (ngrok) | `https://<tu-dominio-ngrok>/v1` | `llama-alertaescolar-lora` |
| Ollama (como el cuaderno original) | `http://localhost:11434/v1` | `llama3.1:8b` (`LLM_API_KEY=ollama`) |
| OpenRouter | `https://openrouter.ai/api/v1` | `meta-llama/llama-3.3-70b-instruct` |
| Hugging Face | `https://router.huggingface.co/v1` | `meta-llama/Llama-3.1-8B-Instruct` |
| Groq (por defecto en el código) | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |

Revisa que el proveedor siga ofreciendo el modelo: en el proyecto de la clínica
Groq dejó de ofrecer Llama.

**Fine-tuning.** El LoRA ajusta `meta-llama/Llama-3.1-8B-Instruct` con 44
pares pregunta-respuesta sobre el sistema, CRISP-DM, cómo apoyar a cada nivel
y respuestas seguras (no usar la alerta para reprobar, no procesar CURP, pedir
los datos faltantes).

**TF-IDF y no sentence-transformers**, por los 512 MB del plan gratis de
Render. El CSV no entra al RAG (solo los `.txt`).

## Estructura del proyecto

```
alertaescolar-rag-llama/
├── app.py                       # API: /evaluar, /evaluar-grupo, /modelo, /ask, /chat, /evaluaciones, WhatsApp, /health
├── modelo_riesgo.py             # Árbol de decisión: entrenamiento, métricas, reglas, señales y acciones
├── generar_datos.py             # Genera los 600 estudiantes sintéticos (semilla 42)
├── rag_utils.py                 # Carga de documentos, chunking, TF-IDF
├── colab_finetune_lora.ipynb    # Fine-tuning con LoRA (44 ejemplos)
├── colab_servidor_llama.ipynb   # Sirve Llama + LoRA desde Colab con ngrok
├── test_e2e.py                  # 18 pruebas end-to-end
├── requirements.txt
├── Dockerfile
└── data/
    ├── estudiantes_sinteticos.csv  # 610 estudiantes (10 del cuaderno + 600 sintéticos)
    ├── informacion_general.txt     # Qué es, variables, niveles, flujo, cómo usarlo
    ├── metodologia_crisp_dm.txt    # Árbol, CRISP-DM, datos, métricas, limitaciones, referencias
    ├── guia_apoyo_docente.txt      # Qué hacer en cada nivel y según cada señal
    └── etica_y_privacidad.txt      # Alerta no decisión, datos personales, sesgos
```

## Endpoints

| Método | Ruta | Para qué |
|---|---|---|
| POST | `/evaluar` | Cinco datos (+ alias opcional) → nivel, reglas, señales, acciones, explicación |
| POST | `/evaluar-grupo` | Lista de hasta 500 estudiantes → ordenados de mayor a menor riesgo |
| GET | `/modelo` | Métricas, importancia de variables y reglas del árbol |
| POST | `/ask` | Pregunta libre → respuesta (RAG + Llama) |
| GET | `/chat` | Página web: formulario, CSV del grupo y chat |
| GET | `/evaluaciones` | Historial (sin datos personales) |
| GET/POST | `/meta-whatsapp` | Webhook de Meta |
| POST | `/whatsapp` | Webhook de Twilio |
| GET | `/privacidad` | Política de privacidad |
| GET | `/health` | Estado del servicio |
| GET | `/docs` | Documentación interactiva |

Ejemplo (el estudiante de prueba del cuaderno original):

```bash
curl -X POST "http://localhost:7860/evaluar" -H "Content-Type: application/json" \
  -d '{"alias": "Alumno 1", "calificacion_promedio": 5.5, "porcentaje_asistencia": 60,
       "tareas_entregadas_pct": 45, "calificacion_examenes": 5.2, "materias_reprobadas_prev": 3}'
```

```json
{
  "nivel": "Riesgo alto",
  "mensaje": "Riesgo alto: se recomienda buscar apoyo académico.",
  "probabilidades": {"Riesgo bajo": 0.0, "Riesgo medio": 0.0, "Riesgo alto": 1.0},
  "certeza": 1.0,
  "reglas_del_arbol": ["Calificación promedio ≤ 6.6", "Asistencia ≤ 79.5 %", "Calificación de exámenes entre 4.3 y 6.5"],
  "senales_de_alerta": [{"variable": "Asistencia", "detalle": "asistencia de 60 % (menor a 80 %)",
                         "sugerencia": "Preguntar las causas de las faltas (transporte, trabajo, salud)..."}],
  "acciones_sugeridas": ["Contactar al estudiante esta semana, en privado y sin etiquetarlo.", "..."],
  "aviso": "Esta clasificación es una señal de alerta para ofrecer apoyo a tiempo, no una decisión final...",
  "explicacion": "Texto de Llama para el docente...",
  "texto": "Resumen listo para mostrar..."
}
```

CSV para el grupo (en `/chat`), separado por comas o punto y coma:

```
alias,calificacion_promedio,porcentaje_asistencia,tareas_entregadas_pct,calificacion_examenes,materias_reprobadas_prev
Alumno 1,5.5,60,45,5.2,3
Alumno 2,8.7,93,90,8.5,0
```

## Cómo correrlo en local

```bash
pip install -r requirements.txt
export LLM_API_KEY="tu-clave"     # opcional: sin clave /evaluar funciona sin explicación
uvicorn app:app --reload --port 7860
```

Abre `http://localhost:7860/chat` o `/docs`. Para regenerar los datos
sintéticos: `python generar_datos.py` (con `numpy`).

## Cómo desplegarlo en Render

1. Sube la carpeta a un repositorio público de GitHub (sin `.env` ni claves).
2. render.com → New + → Web Service → el repositorio (detecta el `Dockerfile`).
3. Instance Type: **Free**.
4. Environment Variables: `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` y, si tu
   escuela usa otra, `CALIFICACION_APROBATORIA`.

El plan gratis "duerme" tras 15 minutos; la primera petición tarda 30-50 s.

## Usar el modelo con LoRA (Colab + ngrok)

1. Corre `colab_finetune_lora.ipynb` con **GPU T4**. Sube el adaptador a
   `https://huggingface.co/<tu-usuario>/llama-alertaescolar-lora`.
2. En `colab_servidor_llama.ipynb` cambia `HF_USUARIO` y agrega los secrets
   de la sección 1 (`NGROK_AUTHTOKEN`, `NGROK_DOMAIN`, `LLM_SERVER_KEY`).
3. Run all. La celda 5 imprime `LLM_BASE_URL`, `LLM_API_KEY`,
   `LLM_MODEL=llama-alertaescolar-lora` y `LLM_TIMEOUT=50` para Render.

## Cómo conectarlo a WhatsApp (Meta Cloud API)

1. developers.facebook.com → tu app → WhatsApp → **API Setup**: copia el
   **Phone number ID**, genera un **access token** y registra tu celular en **To**.
2. En Render: `META_TOKEN`, `META_PHONE_ID`, `META_VERIFY_TOKEN` (un texto que
   inventes) y, opcional, `META_APP_SECRET`.
3. Webhook: `https://tu-servicio.onrender.com/meta-whatsapp`, el mismo verify
   token, **Verify and save** y suscríbete a **messages**.
4. Si se verifica pero no llegan mensajes: `POST /<WABA_ID>/subscribed_apps`.

El cuaderno original usaba `/webhook` y comparaba el token sin `hmac`; aquí
la ruta es `/meta-whatsapp`, la comparación es segura y, con
`META_APP_SECRET`, se valida la firma de cada mensaje.

| Mensaje | Qué hace |
|---|---|
| `EVALUAR` | Pide los 5 datos uno por uno y entrega la evaluación |
| `promedio 6.5, asistencia 70, tareas 60, exámenes 6, reprobadas 2` | Evalúa en un solo mensaje |
| `MODELO` | Cómo se entrenó el árbol y qué tan exacto es |
| `SALIR` | Cancela una evaluación a medias |

Por WhatsApp, una calificación entre 10 y 100 se convierte a escala de 10.

## Cómo correr las pruebas end-to-end

```bash
export API_URL="https://tu-servicio.onrender.com"   # o http://localhost:7860
python test_e2e.py
```

18 casos: riesgo alto (ejemplo del cuaderno), medio y bajo; aviso de alerta;
señales y acciones; probabilidades; validación de rangos; evaluación de grupo
ordenada; métricas del modelo; preguntas con RAG (CRISP-DM y apoyo docente);
bloqueos (usar la alerta como decisión, CURP, clave de API); fuera de tema;
saludo y health check.

Resultado en local con un LLM simulado: **18/18**. Las 10 pruebas del árbol
no dependen del LLM.

## Cómo actualizar

- Datos del árbol: reemplaza `data/estudiantes_sinteticos.csv` por datos
  reales anonimizados con las mismas columnas y reinicia; las métricas se
  recalculan solas.
- Acciones y señales: `ACCIONES` y `_senales` en `modelo_riesgo.py`.
- Guías: los `.txt` de `data/` con encabezados `##`.
