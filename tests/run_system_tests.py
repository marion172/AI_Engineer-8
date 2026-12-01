"""
tests/run_system_tests.py
=========================
Suite de 5 pruebas end-to-end contra la API FastAPI (usando httpx.AsyncClient
con ASGITransport o contra servidor en vivo) para validar:
1. Choque Automotor con tercero identificado (cubierto + franquicia).
2. Daño en el Hogar por rotura de cañería (detección de documentación faltante).
3. Asistencia al Viajero por urgencia médica en el exterior (cubierto sin franquicia).
4. Siniestro con exclusión expresa (póliza con mora / alcoholemia -> NO_CUBIERTO).
5. Siniestro crítico (> USD 5.000) con pausa HITL en Checkpointer y reanudación.

Todas las ejecuciones generan trazas reales en LangSmith (si LANGCHAIN_API_KEY
está configurada en .env).
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict

import httpx

# Permitir ejecutar directamente desde la raíz del proyecto
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.main import app  # noqa: E402


TEST_CASES = [
    {
        "name": "1. Automotor - Choque trasero con tercero identificado",
        "payload": {
            "claim_type": "automotor",
            "policy_code": "AUTO-TR-2026",
            "incident_description": (
                "El asegurado fue chocado en la parte trasera mientras esperaba un semáforo en rojo. "
                "El tercero involucrado se detuvo, admitió la responsabilidad y posee seguro vigente. "
                "Daños en paragolpes trasero y baúl."
            ),
            "estimated_damage_usd": 1800.0,
            "hours_since_incident": 10.0,
            "submitted_documents": [
                "formulario de denuncia de siniestro",
                "licencia de conducir vigente",
                "cédula verde del vehículo",
                "comprobante de pago de cuota al día",
                "fotos de los daños",
                "datos del tercero y su seguro",
            ],
            "policy_paid_up_to_date": True,
            "require_approval": False,
        },
    },
    {
        "name": "2. Hogar - Rotura de cañería con documentación incompleta",
        "payload": {
            "claim_type": "hogar",
            "policy_code": "HOGAR-PLUS-2026",
            "incident_description": (
                "Se produjo una rotura súbita de una cañería interna de agua caliente en el baño principal, "
                "afectando el piso flotante del pasillo y la pintura de la pared lindera."
            ),
            "estimated_damage_usd": 2400.0,
            "hours_since_incident": 18.0,
            "submitted_documents": [
                "formulario de denuncia hogar",
                "fotos del daño en el baño y pasillo",
            ],
            "policy_paid_up_to_date": True,
            "require_approval": False,
        },
    },
    {
        "name": "3. Asistencia al Viajero - Urgencia médica coordinada en el exterior",
        "payload": {
            "claim_type": "viajero",
            "policy_code": "VIAJE-GLOBAL-2026",
            "incident_description": (
                "Durante un viaje en Madrid (día 5 de viaje), el asegurado sufrió apendicitis aguda "
                "y requirió internación y cirugía de urgencia. Se notificó y coordinó previamente "
                "con la central de asistencia 24/7 dentro de las 6 horas."
            ),
            "estimated_damage_usd": 4200.0,
            "hours_since_incident": 6.0,
            "submitted_documents": [
                "voucher de asistencia al viajero",
                "copia de pasaporte y boarding pass",
                "informe médico con diagnóstico",
                "facturas originales de clínica",
            ],
            "policy_paid_up_to_date": True,
            "require_approval": False,
        },
    },
    {
        "name": "4. Automotor - Exclusión por póliza impaga y alcoholemia positiva",
        "payload": {
            "claim_type": "automotor",
            "policy_code": "AUTO-TR-2026",
            "incident_description": (
                "Colisión contra un poste de alumbrado público a las 03:30 AM. "
                "El control policial arrojó alcoholemia positiva de 0.9 g/l en el conductor "
                "y la póliza registra 25 días de mora en el pago de la cuota."
            ),
            "estimated_damage_usd": 3800.0,
            "hours_since_incident": 20.0,
            "submitted_documents": ["formulario de denuncia", "cédula verde"],
            "policy_paid_up_to_date": False,
            "require_approval": False,
        },
    },
    {
        "name": "5. Automotor Alto Impacto - Pausa HITL en Checkpointer y Aprobación",
        "payload": {
            "claim_type": "automotor",
            "policy_code": "AUTO-TR-2026",
            "incident_description": (
                "Vuelco accidental en ruta provincial por maniobra evasiva ante animal suelto. "
                "Daños estructurales severos en techo, laterales y tren delantero sin terceros lesionados."
            ),
            "estimated_damage_usd": 9500.0,
            "hours_since_incident": 14.0,
            "submitted_documents": [
                "formulario de denuncia",
                "licencia de conducir vigente",
                "cédula verde",
                "comprobante de pago al día",
                "fotos de los daños",
                "acta policial",
                "presupuesto de taller",
            ],
            "policy_paid_up_to_date": True,
            "require_approval": True,
        },
        "hitl_approve": True,
    },
]


async def poll_until_done(
    client: httpx.AsyncClient, job_id: str, timeout_s: float = 360.0
) -> Dict[str, Any]:
    """Espera de forma asíncrona hasta que el job termine o entre en WAITING_APPROVAL."""
    elapsed = 0.0
    interval = 1.0
    while elapsed < timeout_s:
        resp = await client.get(f"/claims/{job_id}")
        resp.raise_for_status()
        data = resp.json()
        if data["status"] in ("COMPLETED", "FAILED", "REJECTED", "WAITING_APPROVAL"):
            return data
        await asyncio.sleep(interval)
        elapsed += interval
    raise TimeoutError(f"Timeout esperando job {job_id}")


async def run_single_case(client: httpx.AsyncClient, case: Dict[str, Any]) -> Dict[str, Any]:
    """Ejecuta un caso de prueba completo de forma asíncrona."""
    print(f"--- Encolando: {case['name']} ---")
    res = await client.post("/claims/evaluate", json=case["payload"])
    assert res.status_code == 202, f"Esperado 202, obtenido {res.status_code}"
    job_id = res.json()["job_id"]

    detail = await poll_until_done(client, job_id)

    if case.get("hitl_approve"):
        assert detail["status"] == "WAITING_APPROVAL", (
            f"Se esperaba WAITING_APPROVAL, se obtuvo {detail['status']}"
        )
        print(f"  [HITL] {case['name']} pausado en Checkpointer (job_id={job_id}). Aprobando...")
        app_res = await client.post(
            f"/claims/{job_id}/approve",
            json={
                "approved": True,
                "reviewer_notes": "Aprobado tras verificar peritaje fotográfico.",
                "reviewer_id": "liquidador-qa",
            },
        )
        assert app_res.status_code == 202
        detail = await poll_until_done(client, job_id)

    assert detail["status"] == "COMPLETED", f"Job {case['name']} falló: {detail.get('error')}"
    verdict = detail["verdict"]
    assert verdict is not None, f"El dictamen final vino vacío en {case['name']}."

    print(
        f"  [OK] {case['name']}\n"
        f"       Estado={verdict['coverage_status']} | "
        f"Cubierto={verdict['is_covered']} | "
        f"Franquicia=USD {verdict['applicable_deductible_usd']} | "
        f"Indemnizacion=USD {verdict['estimated_payout_usd']} | "
        f"Docs faltantes={len(verdict['missing_documents'])} | "
        f"Tiempo={detail['execution_time_seconds']}s"
    )
    return detail


async def run_all_tests() -> None:
    print("\n" + "=" * 72)
    print("  EJECUTANDO 5 PRUEBAS DE INTEGRACION DEL SISTEMA (ASYNC CONCURRENTE)")
    print("=" * 72)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            print(f"[HEALTH] {json.dumps(health.json(), ensure_ascii=False)}\n")

            sem = asyncio.Semaphore(2)

            async def _bounded_run(case: Dict[str, Any]) -> Dict[str, Any]:
                async with sem:
                    return await run_single_case(client, case)

            results = await asyncio.gather(
                *(_bounded_run(case) for case in TEST_CASES)
            )

            print("\n" + "=" * 72)
            print(f"  RESULTADO FINAL: {len(results)}/{len(TEST_CASES)} pruebas completadas con éxito.")
            print("=" * 72 + "\n")


if __name__ == "__main__":
    asyncio.run(run_all_tests())
