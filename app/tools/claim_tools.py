"""
app/tools/claim_tools.py
========================
Herramientas determinísticas con validación Pydantic para:
1. Cálculo exacto de franquicias, deducibles, topes e indemnización neta.
2. Verificación de documentación obligatoria vs. presentada por el asegurado.
"""

import unicodedata
from typing import Dict, List
from langchain_core.tools import tool

from app.schemas import (
    DeductibleCalcInput,
    DeductibleCalcOutput,
    DocChecklistInput,
    DocChecklistOutput,
)


def _normalize_text(text: str) -> str:
    """Normaliza texto removiendo tildes y pasando a minúsculas para cotejo robusto."""
    nfkd = unicodedata.normalize("NFKD", text.lower().strip())
    return "".join(c for c in nfkd if not unicodedata.combining(c))


@tool("calculate_deductible_and_payout", args_schema=DeductibleCalcInput)
async def calculate_deductible_and_payout(
    estimated_damage_usd: float,
    deductible_type: str,
    deductible_value: float,
    min_deductible_usd: float = 0.0,
    insured_sum_usd: float = 0.0,
    coverage_limit_usd: float = 100000.0,
    percentage_base: str = "damage",
) -> str:
    """
    Calcula de forma determinística la franquicia aplicable y el monto neto a indemnizar
    descontando deducible y aplicando el tope máximo de cobertura.
    """
    if deductible_type == "none":
        deductible = 0.0
    elif deductible_type == "fixed":
        deductible = float(deductible_value)
    else:
        base = insured_sum_usd if (percentage_base == "insured_sum" and insured_sum_usd > 0) else estimated_damage_usd
        deductible = max(base * (float(deductible_value) / 100.0), float(min_deductible_usd))

    deductible = round(deductible, 2)
    exceeds = estimated_damage_usd > deductible
    gross_after_deductible = max(0.0, estimated_damage_usd - deductible)
    net_indemnity = round(min(gross_after_deductible, coverage_limit_usd), 2)

    explanation = (
        f"Daño estimado: USD {estimated_damage_usd:,.2f}. "
        f"Franquicia calculada ({deductible_type}): USD {deductible:,.2f}. "
        f"Tope de cobertura: USD {coverage_limit_usd:,.2f}. "
        f"Indemnización neta estimada: USD {net_indemnity:,.2f}."
    )

    result = DeductibleCalcOutput(
        estimated_damage_usd=round(estimated_damage_usd, 2),
        calculated_deductible_usd=deductible,
        coverage_limit_usd=round(coverage_limit_usd, 2),
        net_indemnity_usd=net_indemnity,
        damage_exceeds_deductible=exceeds,
        explanation=explanation,
    )
    return result.model_dump_json(indent=2)


# Matriz de requisitos documentales por ramo con palabras clave de cotejo
_REQUIRED_DOCS_MATRIX: Dict[str, List[Dict[str, object]]] = {
    "automotor": [
        {"name": "Formulario de denuncia de siniestro", "keywords": ["denuncia", "formulario"]},
        {"name": "Licencia de conducir vigente", "keywords": ["licencia", "registro", "carnet"]},
        {"name": "Cédula de identificación del vehículo", "keywords": ["cedula", "titulo"]},
        {"name": "Comprobante de pago de póliza al día", "keywords": ["pago", "cuota", "comprobante", "debito"]},
        {"name": "Fotos de los daños del vehículo", "keywords": ["foto", "imagen", "evidencia"]},
    ],
    "hogar": [
        {"name": "Formulario de denuncia de siniestro hogar", "keywords": ["denuncia", "formulario"]},
        {"name": "Constancia de titularidad o contrato de alquiler", "keywords": ["titularidad", "escritura", "alquiler", "contrato"]},
        {"name": "Fotografías o video del daño", "keywords": ["foto", "video", "imagen"]},
        {"name": "Informe técnico de profesional matriculado", "keywords": ["informe", "tecnico", "plomero", "electricista", "matricula"]},
        {"name": "Presupuesto detallado de reparación", "keywords": ["presupuesto", "cotizacion"]},
        {"name": "Comprobante de pago de póliza al día", "keywords": ["pago", "cuota", "comprobante"]},
    ],
    "viajero": [
        {"name": "Voucher o certificado de asistencia al viajero", "keywords": ["voucher", "certificado", "poliza"]},
        {"name": "Copia de pasaporte y tarjeta de embarque (boarding pass)", "keywords": ["pasaporte", "boarding", "embarque", "pasaje"]},
        {"name": "Informe médico detallado con diagnóstico", "keywords": ["informe medico", "diagnostico", "historia clinica", "medico"]},
        {"name": "Facturas y recibos originales de gastos", "keywords": ["factura", "recibo", "ticket", "comprobante"]},
    ],
}


@tool("verify_claim_documentation", args_schema=DocChecklistInput)
async def verify_claim_documentation(
    ramo: str,
    submitted_documents: List[str],
    has_third_party: bool = False,
    estimated_damage_usd: float = 0.0,
    is_theft_or_fire: bool = False,
    is_baggage_issue: bool = False,
) -> str:
    """
    Compara la documentación presentada por el asegurado contra los requisitos
    obligatorios de la póliza según el ramo y las circunstancias del siniestro.
    """
    base_reqs = list(_REQUIRED_DOCS_MATRIX.get(ramo, []))

    # Requisitos condicionales según circunstancias del hecho
    if ramo == "automotor":
        if has_third_party:
            base_reqs.append({"name": "Datos del tercero involucrado y su seguro", "keywords": ["tercero", "seguro tercero", "datos tercero"]})
        if is_theft_or_fire or estimated_damage_usd > 2500:
            base_reqs.append({"name": "Denuncia policial o acta de tránsito", "keywords": ["policial", "comisaria", "acta"]})
        if estimated_damage_usd > 350:
            base_reqs.append({"name": "Presupuesto de reparación de taller", "keywords": ["presupuesto", "taller", "cotizacion"]})
    elif ramo == "hogar":
        if is_theft_or_fire:
            base_reqs.append({"name": "Denuncia policial", "keywords": ["policial", "comisaria"]})
    elif ramo == "viajero":
        if is_baggage_issue:
            base_reqs.append({"name": "Formulario PIR de la aerolínea", "keywords": ["pir", "aerolinea", "equipaje"]})

    normalized_submitted = [_normalize_text(d) for d in submitted_documents]

    matched: List[str] = []
    missing: List[str] = []
    required_names: List[str] = []

    for req in base_reqs:
        req_name = str(req["name"])
        keywords = [str(k) for k in req["keywords"]]  # type: ignore[index]
        required_names.append(req_name)

        found = any(
            any(kw in sub for kw in keywords)
            for sub in normalized_submitted
        )
        if found:
            matched.append(req_name)
        else:
            missing.append(req_name)

    total = len(required_names)
    pct = round((len(matched) / total) * 100.0, 1) if total > 0 else 100.0

    output = DocChecklistOutput(
        required_documents=required_names,
        matched_documents=matched,
        missing_documents=missing,
        completeness_pct=pct,
        is_complete=(len(missing) == 0),
    )
    return output.model_dump_json(indent=2)
