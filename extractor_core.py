"""
Motor de extraccion y normalizacion para EXTRACTOR.
Desarrollado por Gonzalo Rugeles Aroca (@gra-runtime)
Salida estricta: JSON plano con exactamente 15 claves en orden fijo.
Soporta PDFs de hasta 50 MB (inline hasta 15 MB, Files API binario para mayores).
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
import traceback
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from google import genai
from google.genai import types

MAX_PDF_BYTES = 50 * 1024 * 1024
INLINE_LIMIT_BYTES = 15 * 1024 * 1024
INTER_PDF_PAUSE_SEC = 2.5
MAX_RETRY_ATTEMPTS = 5
MODEL_NAME = "gemini-helium"

STRICT_KEYS: Tuple[str, ...] = (
    "numero_contrato",
    "objeto",
    "plazo_dias",
    "valor_total",
    "nombre_contratista",
    "cedula_contratista",
    "numero_cdp",
    "valor_cdp",
    "codigo_unidad",
    "fecha_suscripcion",
    "fecha_inicio",
    "fecha_terminacion",
    "codigo_unspsc",
    "correo_contratista",
    "localizacion",
)

LOCKED_FIELDS = {"valor_cdp", "codigo_unidad", "localizacion"}
DATE_FIELDS = {"fecha_suscripcion", "fecha_inicio", "fecha_terminacion"}

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config_local.json"
PROFILE_PATH = APP_DIR / "perfil_calibracion.json"
QUEUE_PATH = APP_DIR / "cola_extractor.json"
HISTORY_PATH = APP_DIR / "historial_extractor.json"
REPORT_CSV_PATH = APP_DIR / "reporte_extractor.csv"
DIAG_PATH = APP_DIR / "diagnostico_extractor.json"


# ---------------------------------------------------------------------------
# Configuracion local, perfil y checkpoint de cola (fuera del ZIP)
# ---------------------------------------------------------------------------

def load_local_config() -> Dict[str, Any]:
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
        except Exception:
            return {}
    return {}


def save_local_config(cfg: Dict[str, Any]) -> None:
    CONFIG_PATH.write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def get_default_output_dir() -> Path:
    cfg = load_local_config()
    saved = cfg.get("output_dir")
    if saved and Path(saved).exists():
        return Path(saved)
    home = Path.home()
    for candidate in (home / "Descargas", home / "Downloads", APP_DIR):
        if candidate.exists():
            return candidate
    return APP_DIR


def get_gemini_api_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key and env_key != "MY_GEMINI_API_KEY":
        return env_key

    env_file = APP_DIR / ".env"
    if env_file.exists():
        try:
            for line in env_file.read_text(encoding="utf-8-sig").splitlines():
                stripped = line.strip()
                if stripped.startswith("GEMINI_API_KEY="):
                    val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                    if val and val != "MY_GEMINI_API_KEY":
                        return val
        except Exception:
            pass

    cfg = load_local_config()
    cfg_key = str(cfg.get("gemini_api_key", "")).strip()
    if cfg_key and cfg_key != "MY_GEMINI_API_KEY":
        return cfg_key
    return ""


def load_calibration_profile() -> Dict[str, Any]:
    if PROFILE_PATH.exists():
        try:
            data = json.loads(PROFILE_PATH.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("sections"), list):
                name = str(data.get("name") or "Perfil base")
                if re.search(r"hrpl|pumarejo|rosario", name, flags=re.IGNORECASE):
                    data["name"] = "Perfil base"
                entity = str(data.get("entity") or "Entidad contratante")
                if re.search(r"hrpl|pumarejo|rosario", entity, flags=re.IGNORECASE):
                    data["entity"] = "Entidad contratante"
                return data
        except Exception:
            pass
    return {"name": "Perfil base", "entity": "Entidad contratante", "sections": [], "anchors": []}


def load_pending_queue() -> List[str]:
    if QUEUE_PATH.exists():
        try:
            data = json.loads(QUEUE_PATH.read_text(encoding="utf-8-sig"))
            if isinstance(data, list):
                return [str(p) for p in data if isinstance(p, str)]
        except Exception:
            pass
    return []


def save_pending_queue(paths: List[str]) -> None:
    try:
        if not paths:
            if QUEUE_PATH.exists():
                QUEUE_PATH.unlink()
            return
        QUEUE_PATH.write_text(
            json.dumps(paths, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def load_completed_signatures() -> Set[Tuple[str, int]]:
    sigs: Set[Tuple[str, int]] = set()
    if not HISTORY_PATH.exists():
        return sigs
    try:
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8-sig"))
        if isinstance(history, list):
            for entry in history:
                if not isinstance(entry, dict):
                    continue
                fname = str(entry.get("filename") or "").lower()
                fsize = int(entry.get("file_size") or 0)
                if fname and fsize > 0:
                    sigs.add((fname, fsize))
    except Exception:
        pass
    return sigs


# ---------------------------------------------------------------------------
# Utilidades de normalizacion deterministica en español
# ---------------------------------------------------------------------------

def _strip_accents(value: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", value)
        if unicodedata.category(ch) != "Mn"
    )


def format_cop(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return "$ " + f"{int(round(value)):,}".replace(",", ".")


def format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


def sanitize_filename(numero_contrato: str, fallback_name: str = "contrato") -> str:
    base = (numero_contrato or "").strip()
    if not base:
        base = re.sub(r"\.pdf$", "", fallback_name or "contrato", flags=re.IGNORECASE).strip()
    cleaned = re.sub(r'[/\\:*?"<>|]', "-", base)
    cleaned = re.sub(r"\s+", " ", cleaned).strip() or "contrato"
    return cleaned if cleaned.lower().endswith(".json") else f"{cleaned}.json"


def deduplicate_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix or ".json"
    counter = 2
    while True:
        alt = directory / f"{stem} ({counter}){suffix}"
        if not alt.exists():
            return alt
        counter += 1


SPANISH_MONTHS = {
    "enero": "01", "febrero": "02", "marzo": "03", "abril": "04",
    "mayo": "05", "junio": "06", "julio": "07", "agosto": "08",
    "septiembre": "09", "setiembre": "09", "octubre": "10",
    "noviembre": "11", "diciembre": "12",
}

SPANISH_UNITS = {
    "cero": 0, "un": 1, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
    "dieciseis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
    "veinte": 20, "veintiun": 21, "veintiuno": 21, "veintiuna": 21,
    "veintidos": 22, "veintitres": 23, "veinticuatro": 24, "veinticinco": 25,
    "veintiseis": 26, "veintisiete": 27, "veintiocho": 28, "veintinueve": 29,
}

SPANISH_TENS = {
    "treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60,
    "setenta": 70, "ochenta": 80, "noventa": 90,
}

SPANISH_HUNDREDS = {
    "cien": 100, "ciento": 100, "doscientos": 200, "doscientas": 200,
    "trescientos": 300, "trescientas": 300, "cuatrocientos": 400, "cuatrocientas": 400,
    "quinientos": 500, "quinientas": 500, "seiscientos": 600, "seiscientas": 600,
    "setecientos": 700, "setecientas": 700, "ochocientos": 800, "ochocientas": 800,
    "novecientos": 900, "novecientas": 900,
}


def parse_spanish_money_words(raw_text: str) -> Optional[int]:
    if not raw_text or not isinstance(raw_text, str):
        return None
    text = _strip_accents(raw_text.lower())
    text = re.sub(r"\bcon\s+cero\s+centavos?\b.*", "", text)
    text = re.sub(r"\bcon\s+\d+\s*/\s*100\b.*", "", text)
    text = re.sub(r"\b(pesos|peso|m/cte|m/l|moneda\s+corriente|moneda\s+legal|colombianos?|cop)\b", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in {"y", "de", "del", "con", "la", "el", "los"}]
    if not tokens:
        return None

    total = 0
    current = 0
    recognized = False
    for token in tokens:
        if token in SPANISH_UNITS:
            current += SPANISH_UNITS[token]
            recognized = True
        elif token in SPANISH_TENS:
            current += SPANISH_TENS[token]
            recognized = True
        elif token in SPANISH_HUNDREDS:
            current += SPANISH_HUNDREDS[token]
            recognized = True
        elif token == "mil":
            if current == 0:
                current = 1
            total += current * 1000
            current = 0
            recognized = True
        elif token in ("millon", "millones"):
            if current == 0:
                current = 1
            if total > 0 and current < 1000 and total % 1000 == 0 and total < 1_000_000:
                total = (total + current) * 1_000_000
            else:
                total += current * 1_000_000
            current = 0
            recognized = True
        elif token in ("billon", "billones"):
            if current == 0:
                current = 1
            total += current * 1_000_000_000_000
            current = 0
            recognized = True

    if not recognized:
        return None
    result = total + current
    return result if result > 0 else None


def is_valid_ddmmyyyy(date_str: str) -> bool:
    m = re.match(r"^(\d{2})/(\d{2})/(\d{4})$", (date_str or "").strip())
    if not m:
        return False
    day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1900 <= year <= 2100 and 1 <= month <= 12):
        return False
    try:
        datetime(year, month, day)
        return True
    except ValueError:
        return False


def parse_spanish_date(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    raw = value.strip()
    if not raw:
        return ""

    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$", raw)
    if m:
        formatted = f"{int(m.group(1)):02d}/{int(m.group(2)):02d}/{int(m.group(3))}"
        return formatted if is_valid_ddmmyyyy(formatted) else raw

    m = re.match(r"^(\d{4})[/-](\d{1,2})[/-](\d{1,2})", raw)
    if m:
        formatted = f"{int(m.group(3)):02d}/{int(m.group(2)):02d}/{int(m.group(1))}"
        return formatted if is_valid_ddmmyyyy(formatted) else raw

    norm = _strip_accents(raw.lower())
    m = re.search(
        r"(\d{1,2})\s*(?:\)\s*)?(?:dias?\s+del?\s+mes\s+)?(?:de\s+)?"
        r"(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre)"
        r"(?:\s+(?:de|del))?\s+(\d{4})",
        norm,
    )
    if m:
        formatted = f"{int(m.group(1)):02d}/{SPANISH_MONTHS[m.group(2)]}/{int(m.group(3))}"
        return formatted if is_valid_ddmmyyyy(formatted) else raw

    month_m = re.search(
        r"(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre)",
        norm,
    )
    if month_m:
        month_str = SPANISH_MONTHS[month_m.group(1)]
        paren_day = re.search(r"\((\d{1,2})\)", norm)
        year_digits = re.search(r"\b(20\d{2}|19\d{2})\b", norm)
        year = int(year_digits.group(1)) if year_digits else parse_spanish_money_words(norm[month_m.end():])
        day = int(paren_day.group(1)) if paren_day else None
        if day is None:
            lead = re.search(r"\b(\d{1,2})\b", norm[:month_m.start()])
            if lead:
                day = int(lead.group(1))
        if day and year and 1900 <= year <= 2100:
            formatted = f"{day:02d}/{month_str}/{year}"
            if is_valid_ddmmyyyy(formatted):
                return formatted

    return ""


def parse_pure_integer(value: Any) -> Any:
    if isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        return int(round(value)) if value >= 0 else ""
    if not isinstance(value, str):
        return ""
    s = value.strip()
    if not s:
        return ""
    s = re.sub(r"\$", "", s)
    s = re.sub(r"\s*(cop|pesos|m/cte|m/l)\b.*", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"[,.]0{1,2}$", "", s)
    s = re.sub(r",\d{1,2}$", "", s)
    digits = re.sub(r"\D", "", s)
    return int(digits) if digits else ""


def parse_spanish_term_to_days(value: Any) -> Any:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return int(round(value))
    if not isinstance(value, str):
        return ""
    raw = value.strip()
    if not raw:
        return ""
    if raw.isdigit():
        n = int(raw)
        return n if n > 0 else ""

    norm = _strip_accents(raw.lower())
    total_days = 0
    matched = False

    def extract(pattern: str, mult: int) -> None:
        nonlocal total_days, matched
        m = re.search(pattern, norm)
        if not m:
            return
        qty: Optional[int] = None
        if m.group(2) and m.group(2).isdigit():
            qty = int(m.group(2))
        elif m.group(1) and m.group(1).isdigit():
            qty = int(m.group(1))
        elif m.group(1):
            qty = parse_spanish_money_words(m.group(1))
        if qty and qty > 0:
            total_days += qty * mult
            matched = True

    extract(r"([a-z0-9]+)(?:\s*\(\s*(\d+)\s*\))?\s*anos?\b", 360)
    extract(r"([a-z0-9]+)(?:\s*\(\s*(\d+)\s*\))?\s*mes(?:es)?\b", 30)
    extract(r"([a-z0-9]+)(?:\s*\(\s*(\d+)\s*\))?\s*dias?\b", 1)

    if matched and total_days > 0:
        return total_days
    fb = parse_pure_integer(raw)
    return fb if isinstance(fb, int) and fb > 0 else ""


def normalize_digits_only(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(int(value))
    if not isinstance(value, str):
        return ""
    return re.sub(r"\D", "", value)


def normalize_unspsc(value: Any) -> str:
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value)
    if not isinstance(value, str):
        return ""
    cleaned = re.sub(r"\.+$", "", value.strip())
    if not cleaned:
        return ""
    codes = re.findall(r"\b\d{6,10}\b", cleaned)
    if codes:
        return ", ".join(dict.fromkeys(codes))
    parts = [re.sub(r"\.+$", "", p.strip()) for p in re.split(r"[,;\n|]+", cleaned) if p.strip()]
    return ", ".join(dict.fromkeys(parts))


def normalize_email(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    raw = re.sub(r"[\s,;]+$", "", value.strip().lower())
    m = re.search(r"[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}", raw, flags=re.IGNORECASE)
    return m.group(0).lower() if m else raw


def build_strict_record(data: Dict[str, Any]) -> Dict[str, Any]:
    valor_total = data.get("valor_total", "")
    valor_total = valor_total if isinstance(valor_total, int) else ""
    plazo_dias = data.get("plazo_dias", "")
    plazo_dias = plazo_dias if isinstance(plazo_dias, int) else ""

    return {
        "numero_contrato": str(data.get("numero_contrato") or ""),
        "objeto": str(data.get("objeto") or ""),
        "plazo_dias": plazo_dias,
        "valor_total": valor_total,
        "nombre_contratista": str(data.get("nombre_contratista") or ""),
        "cedula_contratista": str(data.get("cedula_contratista") or ""),
        "numero_cdp": str(data.get("numero_cdp") or ""),
        "valor_cdp": valor_total,
        "codigo_unidad": "00-00-00",
        "fecha_suscripcion": str(data.get("fecha_suscripcion") or ""),
        "fecha_inicio": str(data.get("fecha_inicio") or ""),
        "fecha_terminacion": str(data.get("fecha_terminacion") or ""),
        "codigo_unspsc": str(data.get("codigo_unspsc") or ""),
        "correo_contratista": str(data.get("correo_contratista") or "").lower(),
        "localizacion": "VALLEDUPAR",
    }


def compute_warnings(record: Dict[str, Any], audit: Dict[str, Any]) -> List[Dict[str, str]]:
    warnings: List[Dict[str, str]] = []
    letras = (audit.get("valor_en_letras") or "").strip()
    letras_num = audit.get("valor_en_letras_num")
    vt = record.get("valor_total")

    if letras:
        if letras_num is None:
            warnings.append({
                "code": "VALOR_LETRAS_UNPARSED",
                "field": "valor_total",
                "severity": "warn",
                "message": "No se pudo interpretar automáticamente el valor en letras; verifica dígito a dígito.",
            })
        elif isinstance(vt, int) and letras_num != vt:
            warnings.append({
                "code": "VALOR_LETRAS_MISMATCH",
                "field": "valor_total",
                "severity": "error",
                "message": f"El valor en letras ({format_cop(letras_num)}) no coincide con valor_total ({format_cop(vt)}).",
            })
        elif vt == "":
            warnings.append({
                "code": "VALOR_LETRAS_MISMATCH",
                "field": "valor_total",
                "severity": "warn",
                "message": f"Se detectó valor en letras ({format_cop(letras_num)}) pero valor_total quedó vacío.",
            })

    cdp_orig = audit.get("valor_cdp_original")
    if isinstance(cdp_orig, int) and isinstance(vt, int) and cdp_orig != vt:
        warnings.append({
            "code": "CDP_ORIGINAL_DIFFERS",
            "field": "valor_cdp",
            "severity": "warn",
            "message": f"El valor del CDP en el PDF ({format_cop(cdp_orig)}) difería de valor_total; se forzó valor_cdp = valor_total.",
        })

    for field in DATE_FIELDS:
        val = str(record.get(field) or "")
        if val and not is_valid_ddmmyyyy(val):
            warnings.append({
                "code": "INVALID_DATE",
                "field": field,
                "severity": "warn",
                "message": f"El campo {field} ('{val}') no tiene formato DD/MM/YYYY.",
            })

    email = str(record.get("correo_contratista") or "")
    if email and not re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", email):
        warnings.append({
            "code": "INVALID_EMAIL",
            "field": "correo_contratista",
            "severity": "warn",
            "message": f"El correo '{email}' no parece válido.",
        })

    for key in STRICT_KEYS:
        if key in LOCKED_FIELDS:
            continue
        if record.get(key) in ("", None):
            warnings.append({
                "code": "MISSING_FIELD",
                "field": key,
                "severity": "warn",
                "message": f"Campo vacío o ilegible: {key}.",
            })

    return warnings


def normalize_extraction(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    plazo_orig = str(raw.get("plazo_texto_original") or "").strip()
    plazo_dias = parse_spanish_term_to_days(raw.get("plazo_dias"))
    if plazo_dias == "":
        plazo_dias = parse_spanish_term_to_days(plazo_orig)

    valor_total = parse_pure_integer(raw.get("valor_total"))
    valor_letras = str(raw.get("valor_en_letras") or "").strip()
    valor_letras_num = parse_spanish_money_words(valor_letras) if valor_letras else None
    cdp_orig_parsed = parse_pure_integer(raw.get("valor_cdp_original"))
    valor_cdp_original = cdp_orig_parsed if isinstance(cdp_orig_parsed, int) else None

    numero_cdp_raw = str(raw.get("numero_cdp") or "").strip()
    numero_cdp = re.sub(r"^CDP\s*(No\.?|#)?\s*", "", numero_cdp_raw, flags=re.IGNORECASE)

    record = build_strict_record({
        "numero_contrato": str(raw.get("numero_contrato") or "").strip(),
        "objeto": re.sub(r"\s+", " ", str(raw.get("objeto") or "")).strip(),
        "plazo_dias": plazo_dias,
        "valor_total": valor_total,
        "nombre_contratista": re.sub(r"\s+", " ", str(raw.get("nombre_contratista") or "")).strip(),
        "cedula_contratista": normalize_digits_only(raw.get("cedula_contratista")),
        "numero_cdp": numero_cdp,
        "fecha_suscripcion": parse_spanish_date(raw.get("fecha_suscripcion")),
        "fecha_inicio": parse_spanish_date(raw.get("fecha_inicio")),
        "fecha_terminacion": parse_spanish_date(raw.get("fecha_terminacion")),
        "codigo_unspsc": normalize_unspsc(raw.get("codigo_unspsc")),
        "correo_contratista": normalize_email(raw.get("correo_contratista")),
    })

    audit: Dict[str, Any] = {
        "valor_en_letras": valor_letras,
        "valor_en_letras_num": valor_letras_num,
        "valor_cdp_original": valor_cdp_original,
        "plazo_texto_original": plazo_orig,
        "page_locations": raw.get("page_locations") if isinstance(raw.get("page_locations"), dict) else {},
    }
    audit["warnings"] = compute_warnings(record, audit)
    return record, audit


def revalidate_record(record: Dict[str, Any], audit: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    strict = build_strict_record({
        **record,
        "cedula_contratista": normalize_digits_only(record.get("cedula_contratista")),
        "codigo_unspsc": normalize_unspsc(record.get("codigo_unspsc")),
        "correo_contratista": normalize_email(record.get("correo_contratista")),
    })
    new_audit = dict(audit)
    letras = (new_audit.get("valor_en_letras") or "").strip()
    new_audit["valor_en_letras_num"] = parse_spanish_money_words(letras) if letras else None
    new_audit["warnings"] = compute_warnings(strict, new_audit)
    return strict, new_audit


def build_strict_json(record: Dict[str, Any]) -> str:
    return json.dumps(build_strict_record(record), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Prompt de extraccion usando perfil_calibracion.json
# ---------------------------------------------------------------------------

def build_system_instruction(profile: Dict[str, Any]) -> str:
    sections = sorted(profile.get("sections", []), key=lambda s: s.get("order", 99))
    sec_lines = "\n".join(
        f"{s.get('order', '')}. {s.get('name', '')} (encabezado: \"{s.get('typical_heading', '')}\"). {s.get('notes', '')}"
        for s in sections
    )
    anchor_lines = "\n".join(
        f"- {a.get('field', '')}: sección \"{a.get('section_name', '')}\" | ancla \"{a.get('anchor_text', '')}\" | regla: {a.get('extraction_rule', '')}"
        for a in profile.get("anchors", [])
    )
    return (
        "Eres un auditor documental experto en contratación estatal colombiana.\n"
        "Analiza el expediente contractual escaneado en PDF adjunto y devuelve ÚNICAMENTE un objeto JSON.\n"
        "REGLAS ESTRICTAS:\n"
        "1. No inventes datos faltantes; si no aparece o es ilegible devuelve cadena vacía \"\".\n"
        "2. Fuentes documentales obligatorias:\n"
        "   - numero_contrato, objeto, plazo_dias/plazo_texto_original, valor_total/valor_en_letras, "
        "nombre_contratista, cedula_contratista, numero_cdp, fecha_suscripcion: PRIMERA PÁGINA DEL CONTRATO.\n"
        "   - fecha_inicio y fecha_terminacion: ACTA DE INICIO.\n"
        "   - codigo_unspsc: ESTUDIOS PREVIOS (todos los códigos separados por coma y espacio).\n"
        "   - correo_contratista: SIEMPRE de la PRIMERA hoja de vida del SIGEP, en minúsculas.\n"
        "3. Verifica DÍGITO POR DÍGITO valor_total contra el valor escrito en letras (valor_en_letras).\n"
        "4. Copia textualmente valor_en_letras y plazo_texto_original.\n"
        "5. Si el CDP en el PDF tiene otro valor, indícalo en valor_cdp_original.\n"
        "6. Convierte plazo_dias usando 1 mes = 30 días, 1 año = 360 días. Fechas DD/MM/YYYY.\n"
        "7. Incluye page_locations con página y documento de cada campo.\n"
        f"\nPERFIL: {profile.get('name', 'Perfil base')}\n"
        f"Secciones referenciales:\n{sec_lines}\n\n"
        f"Anclas textuales:\n{anchor_lines}\n"
        "\nCLAVES EXACTAS DEL JSON DE SALIDA:\n"
        "numero_contrato, objeto, plazo_texto_original, plazo_dias, valor_total, valor_en_letras, "
        "nombre_contratista, cedula_contratista, numero_cdp, valor_cdp_original, fecha_suscripcion, "
        "fecha_inicio, fecha_terminacion, codigo_unspsc, correo_contratista, page_locations."
    )


def _create_genai_client(api_key: str) -> genai.Client:
    try:
        http_opts = types.HttpOptions(timeout=180_000)
        return genai.Client(api_key=api_key, http_options=http_opts)
    except Exception:
        return genai.Client(api_key=api_key)


def _parse_json_loose(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", cleaned, flags=re.IGNORECASE)
    if m:
        cleaned = m.group(1).strip()
    return json.loads(cleaned)


def _parse_retry_delay_sec(err_msg: str, attempt: int) -> int:
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*s", err_msg, flags=re.IGNORECASE)
    if m:
        return min(90, max(5, int(float(m.group(1)) + 1)))
    fallback = [10, 20, 30, 45]
    idx = min(len(fallback) - 1, max(0, attempt - 1))
    return fallback[idx]


def _extract_with_retry(
    client: genai.Client,
    pdf_path: Path,
    profile: Dict[str, Any],
    on_status: Optional[Callable[[str], None]] = None,
    stop_event: Optional[Any] = None,
) -> Dict[str, Any]:
    size = pdf_path.stat().st_size
    if size > MAX_PDF_BYTES:
        raise ValueError(f"El PDF supera el límite de 50 MB ({format_bytes(size)}).")
    if size == 0:
        raise ValueError("El archivo PDF está vacío.")

    with pdf_path.open("rb") as fh:
        head = fh.read(64)
    if b"%PDF-" not in head:
        raise ValueError("El archivo no tiene una cabecera PDF válida.")

    system_instruction = build_system_instruction(profile)
    prompt_text = (
        f'Extrae los datos contractuales del expediente "{pdf_path.name}" '
        "cumpliendo exactamente las reglas y verificando valor_total contra valor_en_letras."
    )

    uploaded_file = None
    try:
        if size > INLINE_LIMIT_BYTES:
            if on_status:
                on_status(f"Subiendo PDF grande ({format_bytes(size)})…")
            with pdf_path.open("rb") as pdf_fh:
                uploaded_file = client.files.upload(
                    file=pdf_fh,
                    config=types.UploadFileConfig(
                        mime_type="application/pdf",
                        display_name=_strip_accents(pdf_path.name)[:120] or "expediente.pdf",
                    ),
                )
            start_wait = time.time()
            while (
                getattr(uploaded_file, "state", None) == "PROCESSING"
                or str(getattr(uploaded_file, "state", "")).endswith("PROCESSING")
            ):
                if stop_event is not None and stop_event.is_set():
                    raise InterruptedError("Cola detenida por el usuario.")
                if time.time() - start_wait > 150:
                    raise RuntimeError("Tiempo de espera agotado procesando el PDF grande (150 s).")
                time.sleep(1.5)
                uploaded_file = client.files.get(name=uploaded_file.name)
            state_str = str(getattr(uploaded_file, "state", ""))
            if "FAILED" in state_str:
                raise RuntimeError("El servicio no pudo procesar este PDF grande.")

        for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
            if stop_event is not None and stop_event.is_set():
                raise InterruptedError("Cola detenida por el usuario.")
            try:
                if on_status and attempt > 1:
                    on_status(f"Reintentando ({attempt}/{MAX_RETRY_ATTEMPTS})…")

                if uploaded_file is not None:
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=[uploaded_file, prompt_text],
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            response_mime_type="application/json",
                        ),
                    )
                else:
                    pdf_bytes = pdf_path.read_bytes()
                    response = client.models.generate_content(
                        model=MODEL_NAME,
                        contents=[
                            types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf"),
                            prompt_text,
                        ],
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            response_mime_type="application/json",
                        ),
                    )

                raw_text = (getattr(response, "text", None) or "").strip()
                if not raw_text:
                    raise RuntimeError("La respuesta recibida vino vacía.")
                return _parse_json_loose(raw_text)

            except InterruptedError:
                raise
            except Exception as exc:
                msg = str(exc)
                retryable = any(
                    k in msg
                    for k in ("429", "RESOURCE_EXHAUSTED", "quota", "503", "UNAVAILABLE", "overloaded", "timeout", "timed out")
                )
                if not retryable or attempt >= MAX_RETRY_ATTEMPTS:
                    raise
                wait_sec = _parse_retry_delay_sec(msg, attempt)
                for remaining in range(wait_sec, 0, -1):
                    if stop_event is not None and stop_event.is_set():
                        raise InterruptedError("Cola detenida por el usuario.")
                    if on_status:
                        on_status(f"Cuota/red: reintento {attempt + 1}/{MAX_RETRY_ATTEMPTS} en {remaining} s…")
                    time.sleep(1)

        raise RuntimeError("Se agotaron los reintentos para este archivo.")
    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception:
                pass


def process_pdf_file(
    pdf_path: Path,
    output_dir: Path,
    profile: Dict[str, Any],
    api_key: str,
    on_status: Optional[Callable[[str], None]] = None,
    stop_event: Optional[Any] = None,
) -> Dict[str, Any]:
    client = _create_genai_client(api_key)
    raw = _extract_with_retry(client, pdf_path, profile, on_status=on_status, stop_event=stop_event)
    record, audit = normalize_extraction(raw)

    output_dir.mkdir(parents=True, exist_ok=True)
    desired_name = sanitize_filename(record["numero_contrato"], pdf_path.name)
    out_path = deduplicate_path(output_dir, desired_name)
    out_path.write_text(build_strict_json(record), encoding="utf-8")

    return {
        "pdf_path": str(pdf_path),
        "filename": pdf_path.name,
        "file_size": pdf_path.stat().st_size,
        "output_path": str(out_path),
        "output_name": out_path.name,
        "record": record,
        "audit": audit,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Persistencia local: reporte CSV, historial y diagnostico
# ---------------------------------------------------------------------------

def append_report_and_history(result: Dict[str, Any]) -> None:
    record = result["record"]
    audit = result["audit"]

    row = {
        "fecha": result.get("completed_at", ""),
        "archivo_pdf": result.get("filename", ""),
        "archivo_json": result.get("output_name", ""),
        "numero_contrato": record.get("numero_contrato", ""),
        "nombre_contratista": record.get("nombre_contratista", ""),
        "cedula_contratista": record.get("cedula_contratista", ""),
        "valor_total": record.get("valor_total", ""),
        "plazo_dias": record.get("plazo_dias", ""),
        "fecha_inicio": record.get("fecha_inicio", ""),
        "fecha_terminacion": record.get("fecha_terminacion", ""),
        "advertencias": len(audit.get("warnings", [])),
    }

    write_header = not REPORT_CSV_PATH.exists()
    try:
        with REPORT_CSV_PATH.open("a", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    except Exception:
        pass

    try:
        history: List[Dict[str, Any]] = []
        if HISTORY_PATH.exists():
            history = json.loads(HISTORY_PATH.read_text(encoding="utf-8-sig"))
            if not isinstance(history, list):
                history = []
        history.insert(0, result)
        HISTORY_PATH.write_text(
            json.dumps(history[:500], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def append_diagnostic(filename: str, error: Exception) -> None:
    try:
        entries: List[Dict[str, Any]] = []
        if DIAG_PATH.exists():
            entries = json.loads(DIAG_PATH.read_text(encoding="utf-8-sig"))
            if not isinstance(entries, list):
                entries = []
        entries.insert(0, {
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "archivo": filename,
            "error": str(error),
            "trace": traceback.format_exc(),
        })
        DIAG_PATH.write_text(
            json.dumps(entries[:150], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
