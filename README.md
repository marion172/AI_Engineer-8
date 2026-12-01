# Evaluador de Pólizas de Seguro y Cobertura de Siniestros

Sistema Intelligence de grado de producción para la evaluación automatizada de siniestros (**Automotor**, **Hogar Integral** y **Asistencia al Viajero**) contra las pólizas contratadas.

Ante un reporte de siniestro, el sistema determina de forma fundamentada:
1. **Si el evento está cubierto** o si aplica alguna exclusión o incumplimiento de plazo/vigencia.
2. **Qué franquicias / deducibles y topes** corresponden según la cláusula exacta de la póliza.
3. **Qué documentación falta** comparando los adjuntos presentados contra los requisitos obligatorios del ramo.

---

## Arquitectura e Integración

Este proyecto unifica e integra en una sola arquitectura asíncrona los módulos previos:
- **RAG Híbrido Asíncrono (`app/rag/`):** Combina búsqueda léxica **BM25** y búsqueda semántica vectorial con fusión **RRF (Reciprocal Rank Fusion)** y filtrado por metadatos (`ramo`: `automotor`, `hogar`, `viajero`, `general`).
- **Orquestación Multi-Agente con Supervisor (`app/agents/` + `app/graph.py`):** Grafo de **LangGraph** completamente asíncrono (`async`/`await`) con validación de entradas/salidas en **Pydantic** (`app/schemas.py`).
- **Persistencia Real (`AsyncSqliteSaver` + `redis.asyncio`):** Checkpointer persistente en disco para que las evaluaciones y pausas **Human-in-the-Loop (HITL)** no se pierdan ante un reinicio del servidor, junto con cola/estado en Redis.
- **API Profesional (`app/main.py`):** Endpoints FastAPI no bloqueantes (`202 Accepted` + polling + endpoint de aprobación HITL + Swagger en `/docs`).
- **Observabilidad (`app/observability.py`):** Trazabilidad completa en **LangSmith** (latencias, nodos, tokens y costo estimado).

---

## Diagrama de Flujo del Grafo de Agentes

```mermaid
flowchart TD
    START([Inicio: POST /claims/evaluate]) --> SUP[Supervisor]
    SUP -->|Falta contexto de poliza| RAG[Policy RAG Agent<br/>RAG Hibrido BM25 + Vectorial]
    RAG --> SUP
    SUP -->|Falta calculo o control documental| ANA[Claims Analyst<br/>Franquicias y Checklist Pydantic]
    ANA --> SUP
    SUP -->|Monto critico o require_approval| HITL{Human-in-the-Loop<br/>Checkpointer Interrupt}
    HITL -->|APPROVED via POST /approve| SYN[Synthesizer<br/>Dictamen Final Pydantic]
    HITL -->|REJECTED| END_NODE([Fin])
    SUP -->|Analisis completo| SYN
    SYN --> END_NODE
```

---

## Estructura del Proyecto

```text
├── app/
│   ├── main.py                  # API FastAPI asíncrona y documentación Swagger
│   ├── config.py                # Configuración centralizada con pydantic-settings (.env)
│   ├── schemas.py               # Modelos Pydantic (API, tools y dictamen final)
│   ├── graph.py                 # Grafo LangGraph + AsyncSqliteSaver Checkpointer
│   ├── worker.py                # Worker en segundo plano + redis.asyncio
│   ├── observability.py         # Trazas y métricas en LangSmith
│   ├── rag/
│   │   ├── ingest.py            # Carga y chunking con metadatos de pólizas
│   │   └── retriever.py         # Recuperador híbrido async (Vectorial + BM25 + RRF)
│   ├── agents/
│   │   ├── state.py             # Estado compartido y cliente ChatOpenAI async
│   │   ├── supervisor.py        # Nodo Supervisor con límite de iteraciones
│   │   ├── policy_rag_agent.py  # Especialista en cláusulas y exclusiones
│   │   ├── claims_analyst.py    # Especialista en franquicias y control documental
│   │   ├── hitl.py              # Nodo de interrupción y reanudación humana
│   │   └── synthesizer.py       # Emite ClaimFinalVerdict + informe Markdown
│   └── tools/
│       ├── policy_tools.py      # Herramienta RAG con esquema PolicySearchInput
│       └── claim_tools.py       # Calculadora de franquicias y validador documental
├── data/
│   └── policies/                # Base documental de pólizas (Automotor, Hogar, Viajero, Gral.)
├── tests/
│   └── run_system_tests.py      # Suite de 5 pruebas end-to-end del sistema
├── docker-compose.yml           # Orquestación Redis + API
├── Dockerfile                   # Imagen de producción Python 3.11
├── .env.example                 # Plantilla de variables de entorno
└── requirements.txt             # Dependencias del proyecto
```

---

## Instalación y Ejecución

### Opción 1: Con Docker Compose (Recomendado)

1. **Configurar el archivo `.env`:**
   ```bash
   cp .env.example .env
   ```
   Completar con tus claves de API (OpenRouter/OpenAI y LangSmith).

2. **Levantar los servicios:**
   ```bash
   docker compose up --build -d
   ```

3. **Acceder a la documentación interactiva (Swagger UI):**
   👉 **http://localhost:8000/docs**

---

### Opción 2: Ejecución Local en Entorno Virtual

1. **Crear y activar el entorno virtual:**
   ```bash
   python -m venv .venv
   # Windows:
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

2. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Iniciar Redis (opcional) y la API:**
   ```bash
   # Iniciar Redis (opcional, por ejemplo vía Docker; si no está activo usa respaldo en memoria):
   docker run -d --name redis_local -p 6379:6379 redis:7-alpine

   # Iniciar la API con Uvicorn:
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```

Una vez iniciado, abrí la documentación interactiva en: **http://localhost:8000/docs**

---

## Endpoints Principales y Ejemplo de Uso

- `GET /health` — Estado de la API, Redis, índice RAG, Checkpointer y LangSmith.
- `GET /policies` — Pólizas y fragmentos indexados en el motor RAG.
- `POST /claims/evaluate` — Encola la evaluación de un siniestro y devuelve `job_id` (`202 Accepted`).
- `GET /claims/{job_id}` — Consulta el estado, métricas y el dictamen final estructurado.
- `POST /claims/{job_id}/approve` — Aprueba o rechaza una evaluación pausada en `WAITING_APPROVAL` (HITL).

Ejemplo rápido con `curl`:
```bash
curl -X POST http://localhost:8000/claims/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "claim_type": "automotor",
    "policy_code": "AUTO-TR-2026",
    "incident_description": "Choque trasero en semáforo. El tercero admitió culpa y tiene seguro vigente.",
    "estimated_damage_usd": 1800,
    "hours_since_incident": 10,
    "submitted_documents": ["formulario de denuncia", "licencia de conducir vigente", "cédula verde", "fotos de los daños"]
  }'
```

---

## Pruebas del Sistema y Trazabilidad (5 Casos Reales)

La suite [`tests/run_system_tests.py`](tests/run_system_tests.py) ejecuta **5 casos end-to-end** completos (choque automotor, rotura de cañería en hogar con documentación incompleta, asistencia médica al viajero, exclusión por mora/alcoholemia y siniestro crítico con pausa y reanudación HITL) generando sus trazas en LangSmith:

```bash
python tests/run_system_tests.py
```
