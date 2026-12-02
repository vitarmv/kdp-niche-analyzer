import io
import json
import os
import re
import string
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from google import genai
from google.genai import types
import pandas as pd
from PIL import Image
import streamlit as st

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="KDP Blue Ocean Pro | Minería Real + IA",
    page_icon="🌊",
    layout="wide",
)

st.title("🌊 KDP Blue Ocean Pro")
st.caption(
    "Minería real del autocompletado de Amazon Books + Grounding en vivo + "
    "Mini-Cerebro de competencia y analizador de CSV."
)

# Estado de sesión
for key in [
    "df_raw_suggestions",
    "df_ideas",
    "live_research_md",
    "live_research_sources",
    "competitor_analysis_md",
    "csv_ai_strategy_md",
    "seed_batch_text",
    "vision_val_result",
]:
    if key not in st.session_state:
        st.session_state[key] = None

# ==============================================================================
# CONSTANTES DE MERCADOS Y MODIFICADORES
# ==============================================================================
MARKETS = {
    "🇺🇸 Estados Unidos (Amazon.com - Inglés)": {
        "mid": "ATVPDKIKX0DER",
        "domain": "amazon.com",
        "lop": "en_US",
        "idioma": "INGLÉS",
        "lang_code": "en",
        "contexto": "Amazon.com (Mercado US)",
        "modifiers": [
            "for",
            "book",
            "workbook",
            "guide",
            "diet",
            "cookbook",
            "recipes",
            "journal",
            "logbook",
            "plan",
            "beginners",
            "women",
            "men",
            "seniors",
            "over 50",
            "30 days",
            "meal plan",
            "exercises",
        ],
    },
    "🇪🇸 España (Amazon.es - Español)": {
        "mid": "A1RKKUPIHCS9HS",
        "domain": "amazon.es",
        "lop": "es_ES",
        "idioma": "ESPAÑOL",
        "lang_code": "es",
        "contexto": "Amazon.es (Mercado España)",
        "modifiers": [
            "para",
            "libro",
            "guia",
            "cuaderno",
            "dieta",
            "recetas",
            "diario",
            "plan",
            "principiantes",
            "mujeres",
            "hombres",
            "mayores",
            "adultos",
            "ejercicios",
            "en casa",
            "30 dias",
        ],
    },
    "🇲🇽 México (Amazon.com.mx - Español)": {
        "mid": "A1AM78C64UM0Y8",
        "domain": "amazon.com.mx",
        "lop": "es_MX",
        "idioma": "ESPAÑOL",
        "lang_code": "es",
        "contexto": "Amazon.com.mx (Mercado México)",
        "modifiers": [
            "para",
            "libro",
            "guia",
            "cuaderno",
            "dieta",
            "recetas",
            "diario",
            "plan",
            "principiantes",
            "mujeres",
            "hombres",
            "adultos mayores",
            "ejercicios",
            "30 dias",
        ],
    },
}

STOPWORDS_EN = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was",
    "were", "will", "with", "your", "you", "how", "what", "why", "this",
    "edition", "paperback", "hardcover", "kindle",
}
STOPWORDS_ES = {
    "a", "al", "con", "de", "del", "el", "en", "es", "la", "las", "lo", "los",
    "o", "para", "por", "que", "se", "su", "sus", "tu", "tus", "un", "una",
    "unas", "unos", "y", "como", "mas", "sin", "sobre", "edicion", "tapa",
    "blanda", "dura",
}


# ==============================================================================
# FUNCIONES AUXILIARES: AUTOCOMPLETADO AMAZON BOOKS
# ==============================================================================
def fetch_amazon_suggestions(
    prefix: str,
    mid: str,
    domain: str = "amazon.com",
    lop: str = "en_US",
    alias: str = "stripbooks",
) -> list[str]:
    """Consulta el autocompletado de escritorio de Amazon Books (hasta 10 resultados)."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Accept-Language": f"{lop.replace('_', '-')},{lop.split('_')[0]};q=0.9",
        "Origin": f"https://www.{domain}",
        "Referer": f"https://www.{domain}/",
    }

    # Endpoint principal moderno (emulando barra de escritorio completa)
    params = urllib.parse.urlencode(
        {
            "mid": mid,
            "alias": alias,
            "prefix": prefix,
            "limit": 11,
            "fb": 1,
            "suggestion-type": "KEYWORD",
            "page-type": "Search",
            "lop": lop,
            "site-variant": "desktop",
            "client-info": "amazon-search-ui",
            "event": "onKeyPress",
        }
    )
    url = f"https://completion.amazon.com/api/2017/suggestions?{params}"
    results: list[str] = []
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            results = [
                item.get("value", "").strip()
                for item in data.get("suggestions", [])
                if item.get("value")
            ]
    except Exception:
        results = []

    # Fallback al endpoint clásico si devolvió 0 o 1 sola sugerencia
    if len(results) <= 1:
        try:
            fallback_params = urllib.parse.urlencode(
                {
                    "mkt": 1 if domain == "amazon.com" else 44551,
                    "search-alias": alias,
                    "q": prefix,
                }
            )
            fb_url = f"https://completion.amazon.com/search/complete?{fallback_params}"
            req_fb = urllib.request.Request(fb_url, headers=headers)
            with urllib.request.urlopen(req_fb, timeout=8) as resp_fb:
                fb_data = json.loads(resp_fb.read().decode("utf-8", errors="ignore"))
                if isinstance(fb_data, list) and len(fb_data) >= 2 and isinstance(fb_data[1], list):
                    fb_list = [str(x).strip() for x in fb_data[1] if str(x).strip()]
                    if len(fb_list) > len(results):
                        results = fb_list
        except Exception:
            pass

    return results[:10]


def mine_amazon_books_keywords(
    seed: str,
    market_cfg: dict,
    deep_az: bool = False,
) -> pd.DataFrame:
    """Ejecuta un barrido paralelo de sugerencias reales en Amazon Books."""
    seed_clean = seed.strip()
    prefixes = [seed_clean, f"{seed_clean} "]

    # Modificadores de intención de compra
    for mod in market_cfg["modifiers"]:
        prefixes.append(f"{seed_clean} {mod}")

    # Barrido A-Z opcional para descubrir micronichos ocultos
    if deep_az:
        for ch in string.ascii_lowercase:
            prefixes.append(f"{seed_clean} {ch}")

    # Deduplicar prefijos manteniendo orden
    prefixes = list(dict.fromkeys(prefixes))

    scores: dict[str, dict] = {}
    # 5 hilos paralelos para equilibrar velocidad sin disparar recortes de IP
    with ThreadPoolExecutor(max_workers=5) as executor:
        future_map = {
            executor.submit(
                fetch_amazon_suggestions,
                pref,
                market_cfg["mid"],
                market_cfg["domain"],
                market_cfg.get("lop", "en_US"),
            ): pref
            for pref in prefixes
        }
        for fut in as_completed(future_map):
            pref = future_map[fut]
            suggestions = fut.result()
            for rank, kw in enumerate(suggestions, start=1):
                kw_norm = kw.lower().strip()
                if not kw_norm:
                    continue
                rank_weight = max(1, 11 - rank)
                if kw_norm not in scores:
                    scores[kw_norm] = {
                        "keyword_real": kw_norm,
                        "puntaje_traccion": 0,
                        "apariciones": 0,
                        "mejor_posicion": rank,
                        "palabras": len(kw_norm.split()),
                        "origen_ejemplo": pref,
                    }
                scores[kw_norm]["puntaje_traccion"] += rank_weight
                scores[kw_norm]["apariciones"] += 1
                scores[kw_norm]["mejor_posicion"] = min(
                    scores[kw_norm]["mejor_posicion"], rank
                )

    if not scores:
        return pd.DataFrame()

    df = pd.DataFrame(scores.values())
    df["link_amazon"] = df["keyword_real"].apply(
        lambda k: build_amazon_search_url(k, market_cfg["domain"])
    )
    df = df.sort_values(
        by=["puntaje_traccion", "apariciones", "mejor_posicion"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return df


def _parse_int_clean(val: str) -> int | None:
    digits = re.sub(r"[^0-9]", "", str(val))
    return int(digits) if digits else None


def parse_amazon_page1_text(raw_text: str) -> dict:
    """Extrae métricas clave de Página 1 pegada desde Amazon + Titans Quick View."""
    # 1. Total de resultados
    total_results = None
    res_patterns = [
        r"Total Results\s+([0-9,\.]+)",
        r"of\s+(?:over\s+)?([0-9,\.]+)\s+results",
        r"de\s+(?:más\s+de\s+)?([0-9,\.]+)\s+resultados",
    ]
    for pat in res_patterns:
        m = re.search(pat, raw_text, flags=re.IGNORECASE)
        if m:
            total_results = _parse_int_clean(m.group(1))
            break

    # 2. BSR principales (Books / Kindle Store / Libros), evitando subcategorías
    bsr_matches = []
    # Formato Titans superior: "Books #125,805" o "Kindle Store #258,477"
    for m in re.finditer(
        r"(?:Books|Kindle Store|Libros|Tienda Kindle)\s*#\s*([0-9,\.]+)",
        raw_text,
        flags=re.IGNORECASE,
    ):
        num = _parse_int_clean(m.group(1))
        if num and num >= 1:
            bsr_matches.append(num)

    # Formato caja inferior Titans: "#125,805 in Books (Top 100)" o "#258,477 in Kindle Store"
    for m in re.finditer(
        r"#\s*([0-9,\.]+)\s+(?:in|en)\s+(?:Books|Kindle Store|Libros|Tienda Kindle)",
        raw_text,
        flags=re.IGNORECASE,
    ):
        num = _parse_int_clean(m.group(1))
        if num and num >= 1:
            bsr_matches.append(num)

    # Deduplicar BSRs repetidos por el doble badge de Titans en la misma ficha
    unique_bsrs = []
    seen_bsr = set()
    for b in bsr_matches:
        if b not in seen_bsr:
            seen_bsr.add(b)
            unique_bsrs.append(b)

    # 3. Independently published
    ind_pub_header = re.search(r"Ind\.\s*Published\s+([0-9]+)", raw_text, flags=re.IGNORECASE)
    if ind_pub_header:
        ind_pub_count = int(ind_pub_header.group(1))
    else:
        ind_pub_count = len(
            re.findall(r"Independently published|Publicación independiente", raw_text, flags=re.IGNORECASE)
        )

    # 4. Reseñas promedio (si Titans está en la parte superior)
    avg_reviews = None
    m_rev = re.search(r"Reviews\s+Average\s+([0-9,\.]+)", raw_text, flags=re.IGNORECASE)
    if m_rev:
        avg_reviews = _parse_int_clean(m_rev.group(1))

    # 5. Precio promedio (si Titans está en la parte superior)
    avg_price = None
    m_price = re.search(r"Price\s+Average\s+\$?\s*([0-9]+(?:\.[0-9]+)?)", raw_text, flags=re.IGNORECASE)
    if m_price:
        try:
            avg_price = float(m_price.group(1))
        except ValueError:
            avg_price = None

    return {
        "total_results": total_results,
        "bsrs": sorted(unique_bsrs),
        "ind_pub_count": ind_pub_count,
        "avg_reviews": avg_reviews,
        "avg_price": avg_price,
    }


def evaluate_golden_rule(
    total_results: int | None,
    bsrs: list[int],
    ind_pub_count: int | None = None,
    avg_reviews: float | None = None,
    avg_price: float | None = None,
    max_results: int = 2000,
    min_books_under_100k: int = 3,
    max_avg_reviews: int = 350,
    min_price: float = 9.99,
) -> dict:
    """Evalúa un nicho según la Regla de Oro KDP y devuelve semáforo y checks."""
    under_100k = [b for b in bsrs if b < 100_000]
    under_50k = [b for b in bsrs if b < 50_000]
    best_bsr = min(bsrs) if bsrs else None
    avg_bsr = int(sum(bsrs) / len(bsrs)) if bsrs else None

    checks = []

    # Check 1: Demanda real (el más crítico)
    pass_demand = len(under_100k) >= min_books_under_100k
    checks.append(
        {
            "criterio": f"Demanda real (≥ {min_books_under_100k} libros con BSR < 100.000)",
            "valor": f"{len(under_100k)} libros (<50k: {len(under_50k)})" + (f" | Mejor: #{best_bsr:,}" if best_bsr else ""),
            "estado": "✅ CUMPLE" if pass_demand else "❌ NO CUMPLE",
            "ok": pass_demand,
            "critico": True,
        }
    )

    # Check 2: Competencia en resultados totales
    if total_results is not None:
        pass_results = total_results <= max_results
        checks.append(
            {
                "criterio": f"Competencia acotada (≤ {max_results:,} resultados)",
                "valor": f"{total_results:,} resultados",
                "estado": "✅ CUMPLE" if pass_results else "❌ SATURADO",
                "ok": pass_results,
                "critico": True,
            }
        )
    else:
        pass_results = None
        checks.append(
            {
                "criterio": f"Competencia acotada (≤ {max_results:,} resultados)",
                "valor": "No detectado (ingresalo manualmente si falta)",
                "estado": "⚠️ SIN DATO",
                "ok": True,
                "critico": False,
            }
        )

    # Check 3: Barrera de reseñas
    if avg_reviews is not None:
        pass_reviews = avg_reviews <= max_avg_reviews
        checks.append(
            {
                "criterio": f"Reseñas accesibles (promedio ≤ {max_avg_reviews})",
                "valor": f"{int(avg_reviews):,} reseñas promedio",
                "estado": "✅ CUMPLE" if pass_reviews else "⚠️ ALTA BARRERA",
                "ok": pass_reviews,
                "critico": False,
            }
        )

    # Check 4: Espacio para KDP independientes
    if ind_pub_count is not None:
        pass_ind = ind_pub_count >= 3
        checks.append(
            {
                "criterio": "Presencia de KDP independientes (≥ 3 en página 1)",
                "valor": f"{ind_pub_count} libros independientes",
                "estado": "✅ CUMPLE" if pass_ind else "⚠️ DOMINAN EDITORIALES",
                "ok": pass_ind,
                "critico": False,
            }
        )

    # Check 5: Margen de precio
    if avg_price is not None:
        pass_price = avg_price >= min_price
        checks.append(
            {
                "criterio": f"Precio saludable (≥ USD {min_price:.2f})",
                "valor": f"USD {avg_price:.2f}",
                "estado": "✅ CUMPLE" if pass_price else "⚠️ MARGEN BAJO",
                "ok": pass_price,
                "critico": False,
            }
        )

    # Semáforo final
    if not pass_demand:
        veredicto = "🔴 DESCARTADO — SIN TRACCIÓN SUFICIENTE"
        resumen = (
            f"Solo se encontraron {len(under_100k)} libros con BSR < 100.000 "
            f"(se exigen al menos {min_books_under_100k}). El techo de ventas es demasiado bajo."
        )
        nivel = "error"
    elif pass_results is False:
        veredicto = "🔴 DESCARTADO — OCÉANO ROJO (MUCHA COMPETENCIA)"
        resumen = (
            f"Hay demanda ({len(under_100k)} libros < 100k), pero supera los {max_results:,} "
            f"resultados ({total_results:,}). Usá esta keyword como semilla para buscar un sub-nicho."
        )
        nivel = "error"
    else:
        secondary_fails = [c for c in checks if not c["critico"] and not c["ok"]]
        if not secondary_fails:
            veredicto = "🟢 APROBADO — OCÉANO AZUL CON TRACCIÓN"
            resumen = (
                "Cumple la Regla de Oro: buena demanda comprobada, competencia acotada y "
                "condiciones favorables para entrar con un libro nuevo."
            )
            nivel = "success"
        else:
            veredicto = "🟡 INTERESANTE CON CAUTELA — REVISAR DETALLES"
            resumen = (
                "Cumple demanda y cantidad de resultados, pero tiene alguna barrera secundaria "
                "(reseñas altas, editoriales grandes o margen ajustado). Validá bien el ángulo diferenciador."
            )
            nivel = "warning"

    return {
        "veredicto": veredicto,
        "resumen": resumen,
        "nivel": nivel,
        "checks": checks,
        "under_100k": len(under_100k),
        "under_50k": len(under_50k),
        "best_bsr": best_bsr,
        "avg_bsr": avg_bsr,
    }


def slice_long_screenshot(image_bytes: bytes, slice_height: int = 2200, overlap: int = 180) -> list[bytes]:
    """Corta una captura larga en franjas nítidas con solapamiento para que Gemini Vision lea cada BSR."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size

    # Si el ancho es excesivo (>1600px), escalar proporcionalmente manteniendo nitidez
    if w > 1600:
        new_h = int(h * (1600 / w))
        img = img.resize((1600, new_h), Image.Resampling.LANCZOS)
        w, h = img.size

    if h <= slice_height:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return [buf.getvalue()]

    slices: list[bytes] = []
    y = 0
    step = max(400, slice_height - overlap)
    while y < h:
        y_end = min(h, y + slice_height)
        crop = img.crop((0, y, w, y_end))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        slices.append(buf.getvalue())
        if y_end >= h:
            break
        y += step
    return slices


def analyze_titans_screenshots_with_gemini(
    files_bytes: list[bytes],
    api_key: str,
    model_name: str,
) -> dict:
    """Envía franjas de alta resolución a Gemini Vision para extraer métricas exactas de Titans y BSRs."""
    all_parts = []
    for raw_bytes in files_bytes:
        for sl in slice_long_screenshot(raw_bytes):
            all_parts.append(types.Part.from_bytes(data=sl, mime_type="image/png"))

    prompt_vision = """
Analiza estas capturas de pantalla de la Página 1 de resultados de Amazon Books con la extensión Titans Quick View activa.
Algunas franjas tienen un pequeño solapamiento vertical para no cortar libros: NO cuentes libros duplicados si aparecen en dos franjas seguidas.

Extrae con máxima precisión los números visibles:
1. "total_results": número entero de resultados totales (en la barra superior de Titans "Total Results" o arriba a la izquierda "1-16 of X results"). Si no se ve, null.
2. "avg_reviews": promedio de reseñas de la barra superior de Titans ("Reviews -> Average"). Si no se ve, null.
3. "avg_price": precio promedio numérico de la barra superior de Titans ("Price -> Average"). Si no se ve, null.
4. "ind_pub_count": cantidad de libros publicados independientemente ("Ind. Published" en barra superior de Titans, o contando "Independently published" en las fichas). Si no se ve, null.
5. "books_bsr": lista de números enteros con el BSR principal en Books / Kindle Store de CADA libro listado en la página (ej. "#125,805 in Books" o "Books #125,805"). NO incluyas rankings de subcategorías pequeñas (ej. "#15 in Diabetic Cooking"). Un solo BSR por libro.
6. "titles": lista con los títulos/subtítulos visibles de los libros listados (máx. 20).

Devuelve ÚNICAMENTE un objeto JSON válido con exactamente esas 6 claves.
"""
    all_parts.append(prompt_vision)

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    resp = client.models.generate_content(
        model=model_name,
        contents=all_parts,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    data = parse_json_response(resp.text)
    bsrs_clean = sorted(
        [int(b) for b in (data.get("books_bsr") or []) if isinstance(b, (int, float)) and b > 0]
    )
    return {
        "total_results": int(data["total_results"]) if data.get("total_results") is not None else None,
        "avg_reviews": float(data["avg_reviews"]) if data.get("avg_reviews") is not None else None,
        "avg_price": float(data["avg_price"]) if data.get("avg_price") is not None else None,
        "ind_pub_count": int(data["ind_pub_count"]) if data.get("ind_pub_count") is not None else None,
        "bsrs": bsrs_clean,
        "titles": [str(t).strip() for t in (data.get("titles") or []) if str(t).strip()],
    }


def build_amazon_search_url(keyword: str, domain: str) -> str:
    q = urllib.parse.quote_plus(str(keyword).strip())
    return f"https://www.{domain}/s?k={q}&i=stripbooks"


def extract_ngrams(text: str, lang_code: str = "en", min_n: int = 2, max_n: int = 4) -> pd.DataFrame:
    """Extrae frases repetidas (n-gramas) de títulos/subtítulos de competidores."""
    stopwords = STOPWORDS_EN if lang_code == "en" else STOPWORDS_ES
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    counter: Counter = Counter()

    for line in lines:
        tokens = re.findall(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ0-9']+", line.lower())
        seen_in_line = set()
        for n in range(min_n, max_n + 1):
            for i in range(len(tokens) - n + 1):
                gram = tokens[i : i + n]
                # Descartar frases que empiecen o terminen en stopword
                if gram[0] in stopwords or gram[-1] in stopwords:
                    continue
                if all(t in stopwords or t.isdigit() for t in gram):
                    continue
                phrase = " ".join(gram)
                if phrase not in seen_in_line:
                    counter[phrase] += 1
                    seen_in_line.add(phrase)

    rows = [
        {"frase_competencia": phrase, "libros_donde_aparece": count, "palabras": len(phrase.split())}
        for phrase, count in counter.most_common(60)
        if count >= 2
    ]
    return pd.DataFrame(rows)


def extract_grounding_sources(response) -> list[dict]:
    """Extrae enlaces verificados de Google Search Grounding si están presentes."""
    sources = []
    seen = set()
    try:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return sources
        gm = getattr(candidates[0], "grounding_metadata", None)
        chunks = getattr(gm, "grounding_chunks", None) or []
        for ch in chunks:
            web = getattr(ch, "web", None)
            if web and getattr(web, "uri", None):
                uri = web.uri
                if uri not in seen:
                    seen.add(uri)
                    sources.append(
                        {
                            "title": getattr(web, "title", None) or uri,
                            "uri": uri,
                        }
                    )
    except Exception:
        pass
    return sources


def sort_gemini_models(models: list[str]) -> list[str]:
    """Prioriza los modelos Gemini 2.5 Pro y Flash arriba de todo."""
    def priority(name: str) -> tuple[int, str]:
        low = name.lower()
        if "gemini-2.5-pro" in low:
            return (0, low)
        if "gemini-2.5-flash" in low and "lite" not in low:
            return (1, low)
        if "gemini-2.5" in low:
            return (2, low)
        if "gemini-2.0" in low:
            return (3, low)
        return (4, low)

    return sorted(models, key=priority)


def parse_json_response(text: str):
    """Limpia posibles bloques markdown antes de parsear JSON."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


# ==============================================================================
# SIDEBAR: CREDENCIALES Y CONFIGURACIÓN GLOBAL
# ==============================================================================
with st.sidebar:
    st.header("🔑 Credenciales")
    default_key = os.getenv("GEMINI_API_KEY", "")
    api_key_gemini = st.text_input(
        "API Key de Gemini:",
        value=default_key,
        type="password",
        help="También podés definir la variable de entorno GEMINI_API_KEY.",
    )

    if not api_key_gemini:
        st.warning("⚠️ Ingresá tu API Key de Gemini para habilitar los módulos de IA.")
        st.stop()

    try:
        client = genai.Client(api_key=api_key_gemini, http_options=types.HttpOptions(api_version="v1beta"))
        modelos_disponibles = [
            m.name
            for m in client.models.list()
            if "generateContent" in (m.supported_actions or [])
        ]
        modelos_gemini = sort_gemini_models(
            [m for m in modelos_disponibles if "gemini" in m.lower()]
        )
        if not modelos_gemini:
            modelos_gemini = ["models/gemini-2.5-pro", "models/gemini-2.5-flash"]
    except Exception:
        modelos_gemini = ["models/gemini-2.5-pro", "models/gemini-2.5-flash"]

    modelo_seleccionado = st.selectbox(
        "Modelo de IA:",
        modelos_gemini,
        index=0,
        help="Con cuenta paga, Gemini 2.5 Pro da el mejor análisis estratégico.",
    )

    st.divider()
    st.header("⚙️ Mercado y Nicho")

    mercado_label = st.radio("Mercado a explorar:", list(MARKETS.keys()))
    market_cfg = MARKETS[mercado_label]

    macro_nicho = st.text_input(
        "Macro-Nicho / Semilla (en el idioma del mercado):",
        value="insulin resistance" if market_cfg["lang_code"] == "en" else "resistencia a la insulina",
    )

    sel_audiencia = st.selectbox(
        "Audiencia objetivo:",
        [
            "Cualquiera (Dejar que los datos manden)",
            "Mujeres 35-55 años / Perimenopausia",
            "Adultos Mayores / Seniors (60+)",
            "Hombres 40+",
            "Cuidadores / Familiares",
            "Profesionales ocupados / Sedentarios",
            "Principiantes absolutos",
            "✏️ Personalizada (Escribir abajo)...",
        ],
    )
    if sel_audiencia == "✏️ Personalizada (Escribir abajo)...":
        audiencia_objetivo = st.text_input(
            "Especificá tu audiencia:", value="Madres en postparto"
        )
    else:
        audiencia_objetivo = sel_audiencia

    sel_formato = st.selectbox(
        "Formato deseado:",
        [
            "Cualquiera",
            "Workbook / Cuaderno de trabajo interactivo",
            "Guía práctica con plan de 28 o 30 días",
            "Diario guiado / Logbook de seguimiento",
            "Libro de recetas / Meal plan",
            "Guía ilustrada de rutinas y ejercicios en casa",
            "Manual paso a paso (High Content)",
            "✏️ Personalizado (Escribir abajo)...",
        ],
    )
    if sel_formato == "✏️ Personalizado (Escribir abajo)...":
        tipo_formato = st.text_input(
            "Especificá tu formato:", value="Libro de recetas en 15 min"
        )
    else:
        tipo_formato = sel_formato


# ==============================================================================
# PESTAÑAS PRINCIPALES
# ==============================================================================
tab1, tab_val, tab2, tab3 = st.tabs(
    [
        "🔎 1. Minería Real Amazon Books",
        "🚦 2. Validador Regla de Oro",
        "🌐 3. Espía en Vivo (Google Search)",
        "🕵️ 4. Mini-Cerebro y Analizador CSV",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: MINERÍA REAL DEL AUTOCOMPLETADO DE AMAZON BOOKS + GEMINI
# ------------------------------------------------------------------------------
with tab1:
    st.subheader("🔎 Minería de Búsquedas Reales en Amazon Books (`stripbooks`)")
    st.write(
        "Extrae frases que los compradores **realmente escriben hoy** en Amazon Books "
        "(con 1 semilla o en **lote de varias semillas**) y usa Gemini para detectar "
        "los mejores ángulos y armar los metadatos KDP."
    )

    modo_semillas = st.radio(
        "Modo de entrada de semillas:",
        [
            "🎯 1 Semilla (usa el Macro-Nicho de la barra lateral)",
            "🚀 Lote Multi-Semilla (barrer 5–15 nichos en una sola corrida)",
        ],
        horizontal=True,
    )

    seeds_to_mine: list[str] = []
    if "1 Semilla" in modo_semillas:
        if macro_nicho.strip():
            seeds_to_mine = [macro_nicho.strip()]
    else:
        col_s1, col_s2 = st.columns([3, 1])
        with col_s2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("✨ Sugerir 10 Semillas Rentables", use_container_width=True):
                with st.spinner("🧠 Generando 10 semillas cortas para Amazon Books..."):
                    try:
                        client = genai.Client(
                            api_key=api_key_gemini,
                            http_options=types.HttpOptions(api_version="v1beta"),
                        )
                        prompt_seeds = f"""
Actúa como un investigador de nichos de Amazon KDP.
Genera exactamente 10 palabras semilla cortas (1 a 3 palabras máximo cada una) en {market_cfg['idioma']} relacionadas o adyacentes al tema "{macro_nicho}" que tengan alto potencial para libros de no ficción, guías prácticas, workbooks o recetarios en {market_cfg['contexto']}.
Audiencia preferente: {audiencia_objetivo}.
Devuelve ÚNICAMENTE un array JSON de 10 strings cortos (ej. ["cortisol detox", "fatty liver", ...]).
"""
                        r_seeds = client.models.generate_content(
                            model=modelo_seleccionado,
                            contents=prompt_seeds,
                            config=types.GenerateContentConfig(
                                temperature=0.6,
                                response_mime_type="application/json",
                            ),
                        )
                        seed_list = parse_json_response(r_seeds.text)
                        if isinstance(seed_list, list):
                            st.session_state.seed_batch_text = "\n".join(
                                str(s).strip() for s in seed_list if str(s).strip()
                            )
                    except Exception as e:
                        st.error(f"No se pudieron sugerir semillas: {e}")

        default_batch = (
            st.session_state.seed_batch_text
            if st.session_state.seed_batch_text
            else (
                "insulin resistance\nperimenopause\ncortisol detox\nfatty liver\nvagus nerve"
                if market_cfg["lang_code"] == "en"
                else "resistencia a la insulina\nperimenopausia\nhigado graso\ncortisol alto\nnervio vago"
            )
        )
        with col_s1:
            batch_input = st.text_area(
                "Semillas a minar (una por línea, idealmente de 1 a 3 palabras):",
                value=default_batch,
                height=130,
            )
            st.session_state.seed_batch_text = batch_input
        seeds_to_mine = [ln.strip() for ln in batch_input.splitlines() if ln.strip()]

    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        modo_barrido = st.radio(
            "Profundidad del barrido en Amazon:",
            [
                "⚡ Rápido (Modificadores de compra, ~2-4 seg/semilla)",
                "🔬 Profundo (Modificadores + Barrido A-Z, ~6-10 seg/semilla)",
            ],
            horizontal=True,
        )
    with col_b:
        cantidad = st.slider("Oportunidades top a generar", 5, 25, 12)
    with col_c:
        min_words_filter = st.slider("Mínimo palabras (long-tail)", 2, 6, 3)

    if st.button("🚀 Minar Amazon Real + Generar Estrategia", type="primary"):
        if not seeds_to_mine:
            st.warning("Ingresá al menos una semilla válida.")
        else:
            deep_az = "Profundo" in modo_barrido
            frames = []
            prog = st.progress(0, text="📡 Iniciando minería en Amazon Books...")
            for idx_s, s_term in enumerate(seeds_to_mine):
                prog.progress(
                    (idx_s + 1) / len(seeds_to_mine),
                    text=f"📡 Minando '{s_term}' ({idx_s + 1}/{len(seeds_to_mine)}) en {market_cfg['domain']}...",
                )
                df_part = mine_amazon_books_keywords(
                    seed=s_term,
                    market_cfg=market_cfg,
                    deep_az=deep_az,
                )
                if not df_part.empty:
                    df_part["semilla"] = s_term
                    frames.append(df_part)
            prog.empty()

            if not frames:
                df_raw = pd.DataFrame()
            else:
                df_raw = (
                    pd.concat(frames, ignore_index=True)
                    .groupby("keyword_real", as_index=False)
                    .agg(
                        {
                            "puntaje_traccion": "sum",
                            "apariciones": "sum",
                            "mejor_posicion": "min",
                            "palabras": "first",
                            "origen_ejemplo": "first",
                            "semilla": lambda x: ", ".join(dict.fromkeys(x)),
                            "link_amazon": "first",
                        }
                    )
                    .sort_values(
                        by=["puntaje_traccion", "apariciones", "mejor_posicion"],
                        ascending=[False, False, True],
                    )
                    .reset_index(drop=True)
                )

            st.session_state.df_raw_suggestions = df_raw

            if df_raw.empty:
                st.error(
                    "No se recibieron sugerencias de Amazon. "
                    "Probá con semillas más cortas o revisá la conexión."
                )
            else:
                df_filtered_raw = df_raw[df_raw["palabras"] >= min_words_filter].copy()
                if df_filtered_raw.empty:
                    df_filtered_raw = df_raw.copy()

                top_candidates = df_filtered_raw.head(180)[
                    ["keyword_real", "puntaje_traccion", "apariciones", "mejor_posicion", "semilla"]
                ].to_dict(orient="records")

                with st.spinner(
                    f"🧠 Analizando {len(top_candidates)} búsquedas reales con {modelo_seleccionado}..."
                ):
                    try:
                        client = genai.Client(
                            api_key=api_key_gemini,
                            http_options=types.HttpOptions(api_version="v1beta"),
                        )
                        semillas_resumen = ", ".join(seeds_to_mine)
                        prompt = f"""
Actúa como un estratega senior de Amazon KDP orientado a datos reales.
Acabamos de extraer del autocompletado REAL de {market_cfg['contexto']} (departamento Books) la siguiente lista de búsquedas reales de compradores para las semillas [{semillas_resumen}]:

{json.dumps(top_candidates, ensure_ascii=False)}

Preferencias del editor:
- Audiencia objetivo preferente: {audiencia_objetivo}
- Formato preferente: {tipo_formato}
- Idioma OBLIGATORIO de los valores del JSON: {market_cfg['idioma']}

TAREA:
1. Selecciona las {cantidad} MEJORES oportunidades de compra real (alta intención comercial, nicho específico y buena probabilidad de baja competencia), diversificando entre las semillas si hay varias.
2. REGLA DE ORO: El campo "long_tail_keyword" DEBE ser una frase copiada EXACTAMENTE de la lista real entregada arriba (no inventes frases nuevas fuera de esa lista).
3. Descarta nombres de autores famosos, marcas registradas/copyright, libros específicos existentes o búsquedas sin intención de compra de un libro.
4. Prioriza frases con buen puntaje_traccion pero que reflejen un ángulo claro (audiencia, formato, problema concreto o plan accionable).
5. Para cada oportunidad, diseña:
   - "long_tail_keyword": frase exacta tomada de la lista real.
   - "traccion_estimada": "Alta" | "Media-Alta" | "Micro-Nicho".
   - "titulo_kdp": título claro que incluya la keyword principal de forma natural.
   - "subtitulo_kdp": subtítulo persuasivo SEO (beneficio + formato + público), SIN usar barras verticales "|" y SIN promesas médicas prohibidas en Amazon Ads (NO uses "reverse", "cure", "prevent" ni "treat"; usá términos seguros como "manage", "support", "balance", "practical guide").
   - "backend_keywords_7": exactamente 7 casillas de backend keywords de KDP separadas por " | ". Cada casilla DEBE aprovechar entre 40 y 50 caracteres (sin superar 50), sin repetir palabras del título/subtítulo ni marcas registradas.
   - "angulo_psicologico": dolor o deseo principal que dispara la compra.
   - "formato_ideal": formato recomendado (ej. Workbook, Guía 30 días, Recetario, Logbook).

Devuelve ÚNICAMENTE un array JSON válido.
"""
                        response = client.models.generate_content(
                            model=modelo_seleccionado,
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                temperature=0.4,
                                response_mime_type="application/json",
                            ),
                        )
                        datos = parse_json_response(response.text)
                        df_ideas = pd.DataFrame(datos)

                        score_lookup = df_raw.set_index("keyword_real")["puntaje_traccion"].to_dict()
                        df_ideas["puntaje_amazon"] = (
                            df_ideas["long_tail_keyword"]
                            .str.lower()
                            .str.strip()
                            .map(score_lookup)
                            .fillna(0)
                            .astype(int)
                        )
                        df_ideas["validar_amazon"] = df_ideas["long_tail_keyword"].apply(
                            lambda k: build_amazon_search_url(k, market_cfg["domain"])
                        )
                        cols_order = [
                            "long_tail_keyword",
                            "validar_amazon",
                            "puntaje_amazon",
                            "traccion_estimada",
                            "titulo_kdp",
                            "subtitulo_kdp",
                            "backend_keywords_7",
                            "angulo_psicologico",
                            "formato_ideal",
                        ]
                        cols_final = [c for c in cols_order if c in df_ideas.columns]
                        st.session_state.df_ideas = df_ideas[cols_final]
                        st.success(
                            f"Listo: se minaron {len(df_raw)} búsquedas reales en {len(seeds_to_mine)} "
                            f"semilla(s) y se seleccionaron las {len(df_ideas)} mejores oportunidades."
                        )
                    except Exception as e:
                        st.error(f"Error al procesar con Gemini: {e}")

    if st.session_state.df_ideas is not None:
        st.markdown("### 🎯 Oportunidades Seleccionadas (Basadas en Búsquedas Reales)")
        st.dataframe(
            st.session_state.df_ideas,
            hide_index=True,
            use_container_width=True,
            column_config={
                "validar_amazon": st.column_config.LinkColumn(
                    "Validar en Amazon",
                    display_text="🔍 Abrir en Books",
                    help="Abre la búsqueda directo en Amazon Books para chequear BSR con Titans Quick View.",
                ),
                "puntaje_amazon": st.column_config.NumberColumn(
                    "Puntaje Suggest",
                    help="Peso calculado según posición y frecuencia en el autocompletado real de Amazon.",
                ),
            },
        )

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            csv_ideas = st.session_state.df_ideas.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Descargar Estrategia (CSV)",
                data=csv_ideas,
                file_name=f"kdp_estrategia_{macro_nicho.replace(' ', '_')}.csv",
                mime="text/csv",
            )
        with col_dl2:
            if st.session_state.df_raw_suggestions is not None:
                csv_raw = st.session_state.df_raw_suggestions.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    f"⬇️ Descargar Todas las Búsquedas Reales ({len(st.session_state.df_raw_suggestions)} filas)",
                    data=csv_raw,
                    file_name=f"amazon_suggest_raw_{macro_nicho.replace(' ', '_')}.csv",
                    mime="text/csv",
                )

        st.info(
            "📌 **Checklist rápido al abrir cada link con Titans Quick View:** "
            "Buscá menos de **1.000–2.000 resultados**, al menos **3 libros con BSR < 100.000** "
            "en página 1 y libros vendiendo bien con **menos de 100 reseñas**."
        )

    if st.session_state.df_raw_suggestions is not None:
        with st.expander(
            f"📋 Ver lista completa de {len(st.session_state.df_raw_suggestions)} "
            f"búsquedas reales extraídas de Amazon Books"
        ):
            st.dataframe(
                st.session_state.df_raw_suggestions,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "link_amazon": st.column_config.LinkColumn(
                        "Amazon Books", display_text="🔍 Ver"
                    )
                },
            )


# ------------------------------------------------------------------------------
# TAB 2 (NUEVA): VALIDADOR AUTOMÁTICO "REGLA DE ORO" (PÁGINA 1 / TITANS)
# ------------------------------------------------------------------------------
with tab_val:
    st.subheader("🚦 Validador Automático 'Regla de Oro' (Página 1 de Amazon + Titans)")
    st.write(
        "Comprobá en segundos si una keyword realmente pasa el filtro: **demanda real** "
        "(≥ 3 libros con BSR < 100.000 en Página 1) + **competencia acotada** (≤ 2.000 resultados)."
    )

    with st.expander("⚙️ Ajustar umbrales de la Regla de Oro", expanded=False):
        u1, u2, u3, u4 = st.columns(4)
        with u1:
            gr_max_results = st.number_input("Máx. resultados:", value=2000, step=250)
        with u2:
            gr_min_100k = st.number_input("Mín. libros BSR < 100k:", value=3, min_value=1, max_value=10)
        with u3:
            gr_max_reviews = st.number_input("Máx. reseñas promedio:", value=350, step=50)
        with u4:
            gr_min_price = st.number_input("Precio mínimo (USD):", value=9.99, step=1.0)

    modo_val = st.radio(
        "¿Cómo querés cargar los datos de la Página 1 de Amazon?",
        [
            "📸 Subir Captura de Pantalla de Página 1 (corte automático HD + Gemini Vision)",
            "⚡ Carga Rápida Manual (5 datos de la barra violeta de Titans)",
        ],
        horizontal=True,
    )

    val_data = None

    if "Captura" in modo_val:
        st.caption(
            "Arrastrá la captura completa de la Página 1 de Amazon (o varias capturas parciales juntas). "
            "Si la imagen es muy larga, el script la corta automáticamente en franjas HD para leer cada BSR."
        )
        uploaded_imgs = st.file_uploader(
            "Subí tu(s) captura(s) de Página 1 con Titans Quick View visible:",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="titans_screenshot_uploader",
        )

        if uploaded_imgs:
            if st.button("🚦 Analizar Captura(s) con Regla de Oro", type="primary"):
                with st.spinner("🔍 Cortando captura en franjas HD y leyendo BSRs con Gemini Vision..."):
                    try:
                        img_bytes_list = [f.getvalue() for f in uploaded_imgs]
                        st.session_state.vision_val_result = analyze_titans_screenshots_with_gemini(
                            files_bytes=img_bytes_list,
                            api_key=api_key_gemini,
                            model_name=modelo_seleccionado,
                        )
                    except Exception as e:
                        st.error(f"Error al analizar la captura con Gemini Vision: {e}")

        if st.session_state.vision_val_result is not None:
            val_data = st.session_state.vision_val_result
    else:
        st.caption("Copiá los números que ves en la barra violeta superior de Titans Quick View:")
        c_m1, c_m2, c_m3 = st.columns(3)
        with c_m1:
            man_res = st.number_input("Total Results:", min_value=0, value=814, step=50)
            man_ind = st.number_input("Ind. Published:", min_value=0, max_value=20, value=6)
        with c_m2:
            man_cnt_100k = st.number_input("Cuántos libros tienen BSR < 100.000:", min_value=0, max_value=20, value=0)
            man_best_bsr = st.number_input("Mejor BSR (Low):", min_value=1, value=125805, step=5000)
        with c_m3:
            man_rev = st.number_input("Reviews Average:", min_value=0, value=415, step=20)
            man_price = st.number_input("Price Average (USD):", min_value=0.0, value=14.55, step=0.5)

        if st.button("🚦 Evaluar Datos Manuales", type="primary"):
            synthetic_bsrs = [int(man_best_bsr)] if man_cnt_100k == 0 else (
                [int(man_best_bsr)] + [75000] * max(0, int(man_cnt_100k) - 1)
            )
            val_data = {
                "total_results": int(man_res),
                "bsrs": synthetic_bsrs,
                "ind_pub_count": int(man_ind),
                "avg_reviews": float(man_rev),
                "avg_price": float(man_price),
                "titles": [],
            }

    if val_data is not None:
        res = evaluate_golden_rule(
            total_results=val_data["total_results"],
            bsrs=val_data["bsrs"],
            ind_pub_count=val_data["ind_pub_count"],
            avg_reviews=val_data["avg_reviews"],
            avg_price=val_data["avg_price"],
            max_results=int(gr_max_results),
            min_books_under_100k=int(gr_min_100k),
            max_avg_reviews=int(gr_max_reviews),
            min_price=float(gr_min_price),
        )

        if res["nivel"] == "success":
            st.success(f"### {res['veredicto']}\n{res['resumen']}")
        elif res["nivel"] == "warning":
            st.warning(f"### {res['veredicto']}\n{res['resumen']}")
        else:
            st.error(f"### {res['veredicto']}\n{res['resumen']}")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Resultados totales", f"{val_data['total_results']:,}" if val_data["total_results"] is not None else "N/D")
        m2.metric("Libros BSR < 100.000", f"{res['under_100k']} (mín. {int(gr_min_100k)})")
        m3.metric("Mejor BSR detectado", f"#{res['best_bsr']:,}" if res["best_bsr"] else "N/D")
        m4.metric("BSR Promedio", f"#{res['avg_bsr']:,}" if res["avg_bsr"] else "N/D")

        df_checks = pd.DataFrame(res["checks"])[["criterio", "valor", "estado"]]
        st.dataframe(df_checks, hide_index=True, use_container_width=True)

        if val_data["bsrs"]:
            with st.expander(f"📋 Ver los {len(val_data['bsrs'])} BSRs detectados en Página 1 (ordenados de mejor a peor)"):
                df_bsr_list = pd.DataFrame(
                    [
                        {
                            "puesto": i + 1,
                            "BSR": f"#{b:,}",
                            "zona": "🔥 < 50k (Alta tracción)" if b < 50_000 else ("✅ < 100k (Tracción diaria)" if b < 100_000 else "⚪ > 100k"),
                        }
                        for i, b in enumerate(val_data["bsrs"])
                    ]
                )
                st.dataframe(df_bsr_list, hide_index=True, use_container_width=True)

        if val_data.get("titles"):
            with st.expander(f"📚 Títulos detectados en la captura ({len(val_data['titles'])}) — listos para copiar al Mini-Cerebro"):
                st.code("\n".join(val_data["titles"]), language=None)


# ------------------------------------------------------------------------------
# TAB 2: ESPÍA EN VIVO CON GOOGLE SEARCH GROUNDING (API PAGA)
# ------------------------------------------------------------------------------
with tab2:
    st.subheader("🌐 Investigación de Competencia Real en Vivo (Google Search Grounding)")
    st.write(
        "Aprovecha tu **API paga de Gemini** con búsqueda web en tiempo real para "
        "investigar libros reales publicados en ese nicho, quejas frecuentes en reseñas "
        "(Amazon / Goodreads / Reddit) y brechas de contenido comprobables."
    )

    opciones_kw = []
    if st.session_state.df_ideas is not None and "long_tail_keyword" in st.session_state.df_ideas.columns:
        opciones_kw = st.session_state.df_ideas["long_tail_keyword"].tolist()

    col_kw1, col_kw2 = st.columns([2, 1])
    with col_kw1:
        if opciones_kw:
            kw_elegida = st.selectbox(
                "Elegí una keyword minada en la Pestaña 1:",
                opciones_kw,
            )
            kw_custom = st.text_input(
                "O escribí manualmente otra keyword para investigar:",
                value="",
                placeholder="Dejá vacío para usar la seleccionada arriba",
            )
            kw_investigar = kw_custom.strip() or kw_elegida
        else:
            kw_investigar = st.text_input(
                "Keyword / Micro-nicho a investigar en vivo:",
                value=macro_nicho,
            )
    with col_kw2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.link_button(
            "🔍 Abrir esta keyword en Amazon Books",
            build_amazon_search_url(kw_investigar, market_cfg["domain"]),
            use_container_width=True,
        )

    if st.button("🔎 Investigar Competencia Real con Google Search", type="primary"):
        with st.spinner(f"🌐 Buscando libros reales y reseñas para '{kw_investigar}'..."):
            try:
                client = genai.Client(api_key=api_key_gemini, http_options=types.HttpOptions(api_version="v1beta"))
                prompt_live = f"""
Actúa como un investigador editorial de Amazon KDP.
Usa Google Search para investigar en tiempo real el mercado de libros en {market_cfg['contexto']} para la palabra clave exacta: "{kw_investigar}".

Entrega un informe práctico y 100% basado en resultados reales encontrados (no inventes títulos ni métricas que no aparezcan en la búsqueda):
1. **Libros competidores reales detectados:** Lista 5 a 8 libros reales que aparecen para este tema (título exacto, autor si figura, formato/enfoque y rango de precio si se encuentra).
2. **Patrones de palabras clave en títulos y subtítulos:** Qué términos exactos repiten los libros líderes.
3. **Minería de dolores y quejas de lectores (Brechas reales):** Qué critican los compradores en reseñas de Amazon, Goodreads o foros (ej. letra chica, muy teórico, recetas complicadas, falta de plan semanal, contenido repetitivo).
4. **Plan para crear un libro superior:** Estructura concreta (índice tentativo de 6-8 secciones) y 3 diferenciadores claros para superar a la competencia actual.

Responde en español, con formato claro y directo.
"""
                response = client.models.generate_content(
                    model=modelo_seleccionado,
                    contents=prompt_live,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                        tools=[types.Tool(google_search=types.GoogleSearch())],
                    ),
                )
                st.session_state.live_research_md = response.text
                st.session_state.live_research_sources = extract_grounding_sources(response)
            except Exception as e:
                st.error(
                    f"Error ejecutando Google Search Grounding: {e}. "
                    "Asegurate de usar un modelo compatible (ej. gemini-2.5-pro o gemini-2.5-flash)."
                )

    if st.session_state.live_research_md:
        st.markdown(st.session_state.live_research_md)
        if st.session_state.live_research_sources:
            with st.expander(
                f"🔗 Fuentes consultadas en vivo ({len(st.session_state.live_research_sources)})"
            ):
                for src in st.session_state.live_research_sources:
                    st.markdown(f"- [{src['title']}]({src['uri']})")


# ------------------------------------------------------------------------------
# TAB 3: MINI-CEREBRO CASERO (TÍTULOS/RESEÑAS) + ANALIZADOR CSV HELIUM 10
# ------------------------------------------------------------------------------
with tab3:
    subtab_a, subtab_b = st.tabs(
        [
            "🧠 Mini-Cerebro Gratis (Títulos y Reseñas)",
            "📊 Analizador CSV (Helium 10 / Titans)",
        ]
    )

    # --- SUBTAB A: INGENIERÍA INVERSA SIN HERRAMIENTAS PAGAS ---
    with subtab_a:
        st.subheader("🧠 Mini-Cerebro Casero: Frecuencia de Keywords y Análisis de Competidores")
        st.write(
            "Subí directamente el archivo **`amazon_analysis.xlsx`** que descarga Titans Quick View "
            "(botón *Download 1st Page Data*) o pegá manualmente los títulos y subtítulos de los libros "
            "ganadores. Python calcula las frases clave que más se repiten (estilo *Word Frequency* de Cerebro)."
        )

        titans_excel_mc = st.file_uploader(
            "📂 Subir Excel/CSV de Titans ('amazon_analysis.xlsx') — opcional:",
            type=["xlsx", "csv"],
            key="minicerebro_titans_upload",
        )
        titulos_desde_archivo = ""
        if titans_excel_mc is not None:
            try:
                if titans_excel_mc.name.lower().endswith(".xlsx"):
                    df_mc = pd.read_excel(titans_excel_mc)
                else:
                    df_mc = pd.read_csv(titans_excel_mc)
                title_col = next(
                    (c for c in df_mc.columns if "title" in str(c).lower() or "título" in str(c).lower()),
                    df_mc.columns[0],
                )
                titulos_list = [str(t).strip() for t in df_mc[title_col].dropna() if str(t).strip()]
                titulos_desde_archivo = "\n".join(titulos_list)
                st.success(f"✅ Cargados **{len(titulos_list)} títulos** desde `{titans_excel_mc.name}`.")
            except ImportError:
                st.error("Falta `openpyxl` en tu `requirements.txt` para leer archivos `.xlsx`. Agregalo y reiniciá la app.")
            except Exception as e:
                st.error(f"No se pudo leer el archivo: {e}")

        col_in1, col_in2 = st.columns(2)
        with col_in1:
            titulos_pegados = st.text_area(
                "Títulos y subtítulos de competidores ganadores (uno por línea):",
                value=titulos_desde_archivo,
                height=220,
                placeholder=(
                    "The Insulin Resistance Diet Plan & Cookbook: Lose Weight, Manage PCOS...\n"
                    "Insulin Resistance Cookbook for Beginners: 100 Easy Low-Carb Recipes..."
                ),
            )
        with col_in2:
            resenas_pegadas = st.text_area(
                "Reseñas negativas (1-3 estrellas) o datos de BSR/precio (opcional):",
                height=220,
                placeholder=(
                    "Pegá acá quejas reales de compradores de esos libros para que Gemini "
                    "detecte exactamente qué les falta y cómo superarlos..."
                ),
            )

        if titulos_pegados.strip():
            df_ngrams = extract_ngrams(
                titulos_pegados,
                lang_code=market_cfg["lang_code"],
                min_n=2,
                max_n=4,
            )
            if not df_ngrams.empty:
                st.markdown("#### 📈 Frases Clave Más Repetidas entre los Libros Ganadores")
                c_tbl, c_chart = st.columns([1, 1])
                with c_tbl:
                    st.dataframe(df_ngrams, hide_index=True, use_container_width=True)
                with c_chart:
                    chart_df = df_ngrams.head(15).set_index("frase_competencia")[
                        ["libros_donde_aparece"]
                    ]
                    st.bar_chart(chart_df)
            else:
                st.info(
                    "Pegá al menos 3-5 títulos/subtítulos similares para detectar frases repetidas."
                )

            if st.button("🤖 Generar Kit KDP para Vencer a Estos Competidores", type="primary"):
                ngrams_json = (
                    df_ngrams.head(30).to_dict(orient="records")
                    if not df_ngrams.empty
                    else []
                )
                with st.spinner("🧠 Analizando patrones ganadores y brechas reales..."):
                    try:
                        client = genai.Client(api_key=api_key_gemini, http_options=types.HttpOptions(api_version="v1beta"))
                        prompt_comp = f"""
Actúa como un consultor experto en posicionamiento SEO y lanzamientos en Amazon KDP ({market_cfg['contexto']}).
Idioma de los metadatos del libro: {market_cfg['idioma']}. Explicaciones en español.

TÍTULOS Y SUBTÍTULOS REALES DE LA COMPETENCIA EN PÁGINA 1:
{titulos_pegados}

FRASES REPETIDAS DETECTADAS AUTOMÁTICAMENTE (WORD FREQUENCY):
{json.dumps(ngrams_json, ensure_ascii=False)}

RESEÑAS NEGATIVAS / NOTAS ADICIONALES DE ESOS LIBROS:
{resenas_pegadas or "No proporcionadas."}

Genera un plan accionable con:
1. **Keywords obligatorias (Core):** Las 5-8 frases clave que evidentemente están traccionando ventas en estos libros.
2. **Brechas y oportunidades de diferenciación:** Qué repiten todos por igual y cómo destacar (basado en títulos y reseñas).
3. **3 propuestas de Título + Subtítulo KDP** optimizadas en {market_cfg['idioma']} para superar a esta página 1.
4. **Las 7 casillas de Backend Keywords de KDP** (máx. 50 caracteres cada una, sin repetir palabras del título ganador ni nombres de marcas/autores).
5. **Lista inicial de 15 keywords para Amazon Ads** separadas en Exact y Phrase.
"""
                        resp = client.models.generate_content(
                            model=modelo_seleccionado,
                            contents=prompt_comp,
                            config=types.GenerateContentConfig(temperature=0.4),
                        )
                        st.session_state.competitor_analysis_md = resp.text
                    except Exception as e:
                        st.error(f"Error en el análisis de competencia: {e}")

            if st.session_state.competitor_analysis_md:
                st.markdown(st.session_state.competitor_analysis_md)

    # --- SUBTAB B: ANALIZADOR EXPRESS DE CSV (HELIUM 10 / TITANS) ---
    with subtab_b:
        st.subheader("📊 Analizador Express de CSV (Helium 10 Cerebro / Black Box / Titans)")
        st.write(
            "Subí un archivo CSV (o Excel) exportado de Helium 10 o Titans para aplicar "
            "automáticamente los filtros de Matías (volumen mínimo, baja competencia y "
            "cola larga) y armar tus metadatos + campaña de Amazon Ads."
        )

        uploaded_file = st.file_uploader(
            "Subí tu archivo (.csv o .xlsx):", type=["csv", "xlsx"]
        )

        if uploaded_file is not None:
            try:
                if uploaded_file.name.lower().endswith(".xlsx"):
                    df_up = pd.read_excel(uploaded_file)
                else:
                    df_up = pd.read_csv(uploaded_file)
            except Exception as e:
                st.error(f"No se pudo leer el archivo: {e}")
                df_up = None

            if df_up is not None and not df_up.empty:
                st.caption(f"Archivo cargado: {len(df_up)} filas y {len(df_up.columns)} columnas.")
                cols = list(df_up.columns)

                # Detección automática inteligente de columnas típicas de Helium 10 / Titans
                def find_col(patterns: list[str], fallback_idx: int = 0) -> int:
                    for idx, c in enumerate(cols):
                        low = str(c).lower()
                        if any(p in low for p in patterns):
                            return idx
                    return min(fallback_idx, len(cols) - 1)

                c1, c2, c3 = st.columns(3)
                with c1:
                    col_kw = st.selectbox(
                        "Columna de Keyword:",
                        cols,
                        index=find_col(["keyword", "phrase", "search term", "palabra"], 0),
                    )
                with c2:
                    col_vol = st.selectbox(
                        "Columna de Volumen de Búsqueda:",
                        cols,
                        index=find_col(["search volume", "volume", "volumen", "búsqueda"], 1),
                    )
                with c3:
                    col_comp = st.selectbox(
                        "Columna de Productos Competidores:",
                        cols,
                        index=find_col(["competing", "competidores", "results", "resultados"], 2),
                    )

                f1, f2, f3 = st.columns(3)
                with f1:
                    min_vol = st.number_input("Volumen mínimo (Matías usa 80-100):", value=80, step=10)
                with f2:
                    max_comp = st.number_input("Competidores máximos (Matías usa 2000):", value=2000, step=100)
                with f3:
                    min_wc = st.number_input("Mínimo de palabras:", value=3, min_value=1, max_value=8)

                df_work = df_up.copy()
                df_work["_vol"] = pd.to_numeric(
                    df_work[col_vol].astype(str).str.replace(r"[^0-9.]", "", regex=True),
                    errors="coerce",
                ).fillna(0)
                df_work["_comp"] = pd.to_numeric(
                    df_work[col_comp].astype(str).str.replace(r"[^0-9.]", "", regex=True),
                    errors="coerce",
                ).fillna(999999)
                df_work["_wc"] = df_work[col_kw].astype(str).apply(lambda s: len(s.split()))

                df_gold = df_work[
                    (df_work["_vol"] >= min_vol)
                    & (df_work["_comp"] <= max_comp)
                    & (df_work["_wc"] >= min_wc)
                ].copy()

                if not df_gold.empty:
                    df_gold["ratio_oportunidad"] = (
                        df_gold["_vol"] / (df_gold["_comp"] + 1)
                    ).round(3)
                    df_gold["validar_amazon"] = df_gold[col_kw].apply(
                        lambda k: build_amazon_search_url(k, market_cfg["domain"])
                    )
                    df_gold = df_gold.sort_values(
                        by=["ratio_oportunidad", "_vol"], ascending=[False, False]
                    )

                    cols_show = [
                        col_kw,
                        col_vol,
                        col_comp,
                        "ratio_oportunidad",
                        "validar_amazon",
                    ]
                    st.success(
                        f"🏆 Encontradas **{len(df_gold)} joyas** que cumplen tus filtros "
                        f"(de {len(df_up)} filas totales)."
                    )
                    st.dataframe(
                        df_gold[cols_show],
                        hide_index=True,
                        use_container_width=True,
                        column_config={
                            "validar_amazon": st.column_config.LinkColumn(
                                "Validar", display_text="🔍 Ver"
                            )
                        },
                    )

                    csv_gold = df_gold[cols_show].to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "⬇️ Descargar Keywords Filtradas (CSV)",
                        data=csv_gold,
                        file_name="kdp_keywords_filtradas_oro.csv",
                        mime="text/csv",
                    )

                    if st.button("🤖 Limpiar Copyright y Armar Campaña KDP + Ads con Gemini"):
                        top_gold = df_gold[[col_kw, col_vol, col_comp, "ratio_oportunidad"]].head(80).to_dict(orient="records")
                        with st.spinner("🧠 Limpiando ruido/copyright y armando estructura KDP..."):
                            try:
                                client = genai.Client(api_key=api_key_gemini, http_options=types.HttpOptions(api_version="v1beta"))
                                prompt_csv = f"""
Actúa como un especialista en Amazon KDP y Amazon Ads ({market_cfg['contexto']}).
Aquí tienes las keywords filtradas con datos reales (Volumen >= {min_vol}, Competidores <= {max_comp}):

{json.dumps(top_gold, ensure_ascii=False)}

Haz lo siguiente:
1. **Filtra y descarta** cualquier marca registrada, nombre de autor, libro famoso o término irrelevante (indica brevemente cuáles descartaste por riesgo de copyright).
2. **Top 10 Keywords Ganadoras** agrupadas por intención de compra, justificando con sus números reales.
3. **Título, Subtítulo y las 7 Backend Keywords** en {market_cfg['idioma']}.
4. **Estructura lista para Amazon Ads:**
   - Campaña Exact (Top 10 keywords más rentables)
   - Campaña Phrase (5-8 raíces principales)
   - Lista de Negative Keywords sugeridas para no quemar presupuesto.
"""
                                resp = client.models.generate_content(
                                    model=modelo_seleccionado,
                                    contents=prompt_csv,
                                    config=types.GenerateContentConfig(temperature=0.3),
                                )
                                st.session_state.csv_ai_strategy_md = resp.text
                            except Exception as e:
                                st.error(f"Error con Gemini: {e}")

                    if st.session_state.csv_ai_strategy_md:
                        st.markdown(st.session_state.csv_ai_strategy_md)
                else:
                    st.warning(
                        "Ninguna fila cumple todos los filtros actuales. Probá bajar el "
                        "volumen mínimo o subir el máximo de competidores."
                    )
