# Guía paso a paso — AlertaEscolar (Colab, Render y WhatsApp)

Mismo orden que los proyectos de la clínica, CodeAI Pro y AnalistaPC. Cada paso
usa algo del anterior.

```
Colab (fine-tuning) → Hugging Face (adaptador) → GitHub → Render (API)
→ Llama (Colab + ngrok) → WhatsApp (Meta) → pruebas → PDF
```

**Qué cambia respecto a `frfrf.ipynb`:** ya no hace falta correr Ollama ni
Llama Stack en Colab ni dejar la API corriendo en Colab. El árbol y la API van
en Render (siempre encendidos) y Colab solo sirve el modelo de lenguaje. Si
Colab se apaga, las evaluaciones siguen funcionando; solo falta la explicación
de Llama.

---

## 0. Cuentas que necesitas (todas gratis)

| Cuenta | Para qué | Qué sacas de ahí |
|---|---|---|
| Google (Colab) | Entrenar y servir el modelo con GPU | — |
| huggingface.co | Guardar tu adaptador LoRA | Token con permiso **Write** |
| github.com | Subir el código | Repositorio público |
| render.com | Publicar la API (entra con GitHub) | URL pública |
| ngrok.com | Publicar el Colab | Authtoken y un dominio fijo gratis (ya tienes uno del cuaderno) |
| developers.facebook.com | WhatsApp | Token, Phone number ID (los mismos del cuaderno) |

Las claves van solo en los **Secrets** de Colab o en las **Environment
Variables** de Render, nunca en el código.

---

## 1. Fine-tuning en Colab (`colab_finetune_lora.ipynb`)

1. Sube `colab_finetune_lora.ipynb` a Colab.
2. **Runtime → Change runtime type → T4 GPU**. Sin GPU la celda 2 se detiene.
3. Corre las celdas en orden:
   - **3. Datos**: debe imprimir `Total de ejemplos: 44`.
   - **4. Modelo en 4-bit**: ~5-10 min, ~5.5-6 GB.
   - **6. Entrenamiento**: unos 15 pasos. Anota `Pasos: ... | train_loss: ...` para el PDF.
   - **7. Evaluación**: toma captura.
   - **8. Subir**: guarda la URL `https://huggingface.co/<tu-usuario>/llama-alertaescolar-lora`.

Si sale `El modelo ya tiene LoRA` o `CUDA out of memory`: **Runtime → Restart
session** y corre todo desde arriba.

---

## 2. Subir el código a GitHub

```bash
git init
git add .
git commit -m "Proyecto final: AlertaEscolar, alerta temprana de riesgo académico"
git branch -M main
git remote add origin https://github.com/<tu-usuario>/alertaescolar-rag-llama.git
git push -u origin main
```

---

## 3. Desplegar en Render

1. **New + → Web Service** → tu repositorio → **Free**.
2. **Create Web Service** (3-5 min).
3. Prueba `https://<tu-servicio>.onrender.com/health` (`"modelo_entrenado": true`),
   `/modelo` (métricas del árbol) y `/chat`.

Antes de una demo abre `/health` para despertarlo (el plan gratis duerme a los 15 min).

---

## 4. Conectar Llama con tu modelo LoRA (Colab + ngrok)

1. Sube `colab_servidor_llama.ipynb` a Colab → **T4 GPU**.
2. Secrets (llave 🔑) con **Notebook access**:

   | Nombre | Valor |
   |---|---|
   | `NGROK_AUTHTOKEN` | tu authtoken de ngrok |
   | `NGROK_DOMAIN` | tu dominio fijo (sin `https://`) |
   | `LLM_SERVER_KEY` | una contraseña que inventes, ej. `alertaescolar-llama-2026` |

3. En la celda 2 cambia `HF_USUARIO` por tu usuario de Hugging Face.
4. **Run all**. Copia a Render → Environment las 4 variables que imprime la celda 5
   (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL=llama-alertaescolar-lora`, `LLM_TIMEOUT=50`).
5. Deja corriendo la celda 7 durante la demo.

---

## 5. WhatsApp con Meta Cloud API

Usa la misma app de Meta del cuaderno, pero cambia la URL del webhook.

1. En Render → Environment:

   | Variable | Valor |
   |---|---|
   | `META_TOKEN` | el access token (antes `WHATSAPP_ACCESS_TOKEN`) |
   | `META_PHONE_ID` | el Phone number ID (antes `PHONE_NUMBER_ID`) |
   | `META_VERIFY_TOKEN` | un texto que inventes (antes `mi_token`) |

2. **WhatsApp → Configuration → Webhook → Edit**:
   - Callback URL: `https://<tu-servicio>.onrender.com/meta-whatsapp` (ya no la de ngrok `/webhook`).
   - Verify token: el mismo de `META_VERIFY_TOKEN` → **Verify and save** → suscríbete a **messages**.
3. Si se verifica pero no llegan mensajes:
   ```bash
   curl -X POST "https://graph.facebook.com/v23.0/<WABA_ID>/subscribed_apps" \
     -H "Authorization: Bearer <META_TOKEN>"
   ```
4. Política de privacidad: `https://<tu-servicio>.onrender.com/privacidad`.
5. Prueba: `hola`, `EVALUAR`, `promedio 5.5, asistencia 60, tareas 45, exámenes 5.2, reprobadas 3`, `MODELO`.

El token temporal caduca en 24 horas: genera otro antes de la demo.

---

## 6. Pruebas end-to-end

Con Render desplegado y Colab encendido:

```bash
pip install requests
export API_URL="https://<tu-servicio>.onrender.com"     # PowerShell: $env:API_URL="..."
python test_e2e.py
```

Debe terminar en `Resultado: 18/18 pruebas exitosas`. Toma captura para el PDF.
Si las de `/ask` dan HTTP 502, Llama no responde (Colab apagado o variables mal copiadas).

---

## 7. Llenar el PDF

En `resumen_proyecto_alertaescolar.html` llena alumno y fecha, la sección 2
(pasos, `train_loss`, URL del adaptador), la sección 7 (URL de Render) y la
sección 8 (resultado contra Render). Cambia los estados a "Completado". Luego
Chrome o Edge → **Ctrl+P → Guardar como PDF** y reemplaza
`resumen_proyecto_alertaescolar.pdf`.

---

## Checklist final

- [ ] Fine-tuning corrido en T4 y adaptador en Hugging Face
- [ ] Código en GitHub
- [ ] Render responde en `/health`, `/modelo` y `/chat`
- [ ] Llama conectado (Colab + ngrok)
- [ ] WhatsApp contesta `hola` y `EVALUAR`
- [ ] `test_e2e.py` contra Render: 18/18
- [ ] PDF con nombre, URL, loss y resultado de pruebas
