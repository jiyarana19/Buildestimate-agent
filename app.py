"""
BuildEstimate — AI Construction Cost Estimation Agent

Two-step flow (matches how real AI estimating tools work: AI does the first
60-80%, a human verifies before final numbers):
  1. Describe the project (text) + optionally upload photos and/or a PDF
     scope document. The AI reads all of it and extracts project type,
     estimated square footage, and notable site conditions.
  2. You confirm/correct the extracted square footage and project type,
     then the app computes a transparent, category-by-category ROM
     (Rough Order of Magnitude) cost estimate, and an AI agent reviews
     the whole thing to flag which line items carry the most uncertainty
     and why — the same way a real estimator would caveat a fast estimate.

Runs on Google's Gemini free tier — no API costs.
"""

import base64
import io
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from fpdf import FPDF
except ImportError:
    FPDF = None

# ---------------------------------------------------------------- config

st.set_page_config(page_title="BuildEstimate — AI Construction Cost Agent", page_icon="🏗️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace !important; font-weight: 700 !important; letter-spacing: -.01em; }
[data-testid="stMetricLabel"] { font-family: 'IBM Plex Mono', monospace !important; font-size: 11px !important; text-transform: uppercase; letter-spacing: .06em; }
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace !important; }
.stButton>button, .stDownloadButton>button { border-radius: 3px !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)

MODEL_FAST = "gemini-flash-lite-latest"
MODEL_SMART = "gemini-flash-latest"
GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
HISTORY_FILE = Path(__file__).parent / "data" / "history.json"
HISTORY_FILE.parent.mkdir(exist_ok=True)

# ---------------------------------------------------------------- cost model
# ROM (Rough Order of Magnitude) estimating: a base rate/sqft times total
# area, then split across categories by typical industry percentage
# allocation. This is the correct, honest method when you don't have a full
# quantity takeoff (AACE Class 5 estimate, ±30-50% accuracy) — which is
# exactly the situation with photo/description-based input. Ranges are
# national ballpark figures, not live regional pricing.
#
# NOTE ON CURRENCY: India's per-sqft construction cost is NOT simply the US
# rate converted at the exchange rate — labor and material economics are
# structurally different. INR rates below are grounded in current market
# reporting (2026); commercial/industrial INR figures are broader estimates
# since public per-sqft data is sparser for those categories in India — this
# is disclosed in the UI.

BASE_RATES_PER_SQFT_USD = {
    "Residential remodel": (100, 250),
    "Residential new construction": (150, 400),
    "Commercial — standard": (100, 250),
    "Commercial — specialty/high-finish": (250, 450),
    "Light industrial / warehouse": (80, 180),
}

BASE_RATES_PER_SQFT_INR = {
    "Residential remodel": (800, 2000),
    "Residential new construction": (1500, 3200),
    "Commercial — standard": (1800, 3500),
    "Commercial — specialty/high-finish": (3200, 6000),
    "Light industrial / warehouse": (1000, 2000),
}

CATEGORY_SPLIT = {
    "Site Work & Excavation": 0.08,
    "Foundation": 0.10,
    "Framing & Structure": 0.18,
    "Exterior (Roofing, Siding, Windows/Doors)": 0.15,
    "Mechanical, Electrical & Plumbing": 0.22,
    "Interior Finishes": 0.18,
    "Other / Miscellaneous": 0.09,
}

GENERAL_CONDITIONS_RANGE = (0.05, 0.10)   # site overhead, temp facilities, etc.
CONTINGENCY_RANGE = (0.10, 0.20)          # buffer for unknowns

# Regional cost-of-construction tiers, per currency. Rough, general-knowledge
# groupings (not a licensed regional cost index like RSMeans) used to nudge
# the base rate toward a given location. Always disclosed as an
# approximation in the UI and PDF export.
REGION_TIERS_USD = {
    "Very high cost metro (e.g. New York, San Francisco, Honolulu, Boston core)": 1.35,
    "High cost metro (e.g. Los Angeles, Seattle, Washington DC, Chicago)": 1.15,
    "Average cost (typical US metro/suburban area)": 1.00,
    "Lower cost (rural area or lower cost-of-living region)": 0.85,
}
REGION_TIERS_INR = {
    "Metro (Mumbai, Delhi NCR, Bengaluru, Hyderabad, Chennai)": 1.30,
    "Tier-1 city (Pune, Ahmedabad, Kolkata, and similar)": 1.10,
    "Average (typical Indian city/town)": 1.00,
    "Tier-2/3 city or rural area": 0.80,
}

CURRENCIES = {
    "INR": {
        "symbol": "₹",
        "label": "INR (₹)",
        "base_rates": BASE_RATES_PER_SQFT_INR,
        "region_tiers": REGION_TIERS_INR,
        "default_region_tier": "Average (typical Indian city/town)",
        "grouping": "indian",
    },
    "USD": {
        "symbol": "$",
        "label": "USD ($)",
        "base_rates": BASE_RATES_PER_SQFT_USD,
        "region_tiers": REGION_TIERS_USD,
        "default_region_tier": "Average cost (typical US metro/suburban area)",
        "grouping": "western",
    },
}
DEFAULT_CURRENCY = "INR"
PROJECT_TYPES = list(BASE_RATES_PER_SQFT_USD.keys())  # identical keys across currencies

# Caps on how much a single category's range can move from condition-driven
# risk adjustments, so one aggressive AI call can't produce an absurd number.
MAX_CATEGORY_ADJUSTMENT_PCT = 75
MIN_CATEGORY_ADJUSTMENT_PCT = -25

# ---------------------------------------------------------------- Gemini helpers

def get_api_key() -> str:
    return st.secrets.get("GEMINI_API_KEY", "")


def call_gemini_raw(system: str, contents: list, max_tokens: int = 1500, model: str = MODEL_FAST, tools: list = None) -> dict:
    api_key = get_api_key()
    if not api_key:
        raise RuntimeError("No Gemini API key configured. Add GEMINI_API_KEY to .streamlit/secrets.toml.")
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": {"maxOutputTokens": max_tokens},
    }
    if tools:
        body["tools"] = tools
    resp = requests.post(
        f"{GEMINI_BASE}/{model}:generateContent?key={api_key}",
        headers={"Content-Type": "application/json"},
        json=body,
        timeout=90,
    )
    if not resp.ok:
        try:
            detail = resp.json().get("error", {}).get("message", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(f"Gemini API error ({resp.status_code}): {detail}")
    return resp.json()


def call_gemini(system: str, parts: list, max_tokens: int = 1500, model: str = MODEL_FAST) -> str:
    data = call_gemini_raw(system, [{"role": "user", "parts": parts}], max_tokens, model)
    candidates = data.get("candidates", [])
    if not candidates:
        return ""
    result_parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in result_parts).strip()


def image_to_part(uploaded_file) -> dict:
    raw = uploaded_file.getvalue()
    b64 = base64.b64encode(raw).decode("utf-8")
    mime = uploaded_file.type or "image/jpeg"
    return {"inline_data": {"mime_type": mime, "data": b64}}


def extract_pdf_text(file_bytes: bytes) -> str:
    if pdfplumber is None:
        return ""
    lines = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            lines.extend(text.split("\n"))
    return "\n".join(l for l in lines if l.strip())


def clean_json_text(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^```json", "", t, flags=re.I).strip()
    t = re.sub(r"^```", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    return t


# ---------------------------------------------------------------- step 1: analyze project

def analyze_project(description: str, images: list, pdf_text: str) -> dict:
    parts = []
    prompt = (
        "Analyze this construction project. Description:\n" + (description or "(no text description given)")
    )
    if pdf_text:
        prompt += "\n\nScope document text:\n" + pdf_text[:6000]
    parts.append({"text": prompt})
    for img in images:
        parts.append(image_to_part(img))

    system = (
        "You are a construction project scoping assistant. Given a text description, optional site "
        "photos, and optional scope document text, extract project details. Respond with ONLY a raw "
        "JSON object, no markdown, no prose. Fields:\n"
        '- "project_type": exactly one of: "Residential remodel", "Residential new construction", '
        '"Commercial — standard", "Commercial — specialty/high-finish", "Light industrial / warehouse"\n'
        '- "estimated_sqft": your best-guess total square footage as a number, or null if you truly '
        "cannot estimate it from what's given\n"
        '- "scope_summary": one or two plain-language sentences describing the project\n'
        '- "notable_conditions": array of short strings — specific things visible in photos or '
        "mentioned in text that could affect cost (e.g. sloped terrain, existing structure needing "
        "demolition, water/drainage issues, restricted site access, unusual soil visible)\n"
        '- "missing_info": array of short strings — specific information that would meaningfully '
        "improve estimate accuracy (e.g. soil type/geotechnical report, exact dimensions, finish level)"
    )

    text = call_gemini(system, parts, max_tokens=1000, model=MODEL_FAST)
    try:
        data = json.loads(clean_json_text(text))
    except json.JSONDecodeError as e:
        raise RuntimeError("Could not parse project analysis. Try adding more detail to the description.") from e

    if data.get("project_type") not in PROJECT_TYPES:
        data["project_type"] = "Residential remodel"
    return data


# -------------------------------------------------- risk & region assessment

RISK_TYPES = {
    "site_condition": "Site condition",
    "labor_market": "Labor market",
    "material_price": "Material price",
}


def assess_risk_and_region(conditions: list, location: str, scope_summary: str, project_type: str, currency: str = DEFAULT_CURRENCY) -> dict:
    """One Gemini call that turns noted site conditions, labor-market context,
    and material price volatility into quantitative, per-category cost
    adjustments — plus classifies the location into a regional cost tier.
    This is what makes things like 'excavation is hard to estimate' actually
    move the numbers, instead of only being mentioned in prose. Labor and
    material risk are drawn from the model's general knowledge of typical
    patterns, not a live commodity index or job-market feed — always
    disclosed as such in the UI."""
    currency_cfg = CURRENCIES[currency]
    region_tiers = currency_cfg["region_tiers"]
    default_region_tier = currency_cfg["default_region_tier"]
    category_names = list(CATEGORY_SPLIT.keys())
    payload = {
        "conditions": conditions,
        "location": location or None,
        "scope_summary": scope_summary or None,
        "project_type": project_type,
        "category_names": category_names,
        "region_tier_options": list(region_tiers.keys()),
    }
    system = (
        "You support a construction cost estimator. You will get noted site conditions, an optional "
        "location, a scope summary, the project type, the list of valid cost category names, and the "
        "list of valid region tier labels.\n\n"
        "Produce cost adjustments from THREE distinct sources — tag each with its risk_type:\n\n"
        '1. risk_type "site_condition" — for each noted condition that would plausibly shift a SPECIFIC '
        "category's cost range (e.g. sloped/rocky terrain raising Site Work & Excavation, existing "
        "structure needing demolition raising Site Work & Excavation or Framing & Structure).\n\n"
        '2. risk_type "labor_market" — based on the location and project type, is there a plausible '
        "skilled-labor scarcity or high-demand/competition risk that would affect labor-intensive "
        "categories (typically Framing & Structure and/or Mechanical, Electrical & Plumbing)? Consider: "
        "remote/rural locations often have scarce skilled trades (raises cost/risk); dense metro areas "
        "with high construction demand often have competitive labor pricing and scheduling risk; average "
        "areas with normal labor supply need no adjustment — only output an object if there's a genuine "
        "signal, don't force one.\n\n"
        '3. risk_type "material_price" — based on the project type and scope summary, do any materials '
        "implied by the project (steel, lumber/timber, copper wiring, cement/concrete, imported fixtures, "
        "glazing) fall into categories known for price volatility? If so flag the most-affected category "
        "(e.g. steel/lumber-heavy framing -> Framing & Structure, copper-heavy electrical -> Mechanical, "
        "Electrical & Plumbing, imported finishes -> Interior Finishes). Skip this if the scope gives no "
        "signal about materials used.\n\n"
        "For every adjustment object, output:\n"
        '  "risk_type": one of "site_condition", "labor_market", "material_price"\n'
        '  "condition": short label for what triggered this (verbatim condition text for site_condition; '
        "a short phrase you write for labor_market/material_price, e.g. \"Remote rural location — skilled "
        'trade scarcity\" or \"Steel-frame structure — price volatility\")\n'
        '  "category": exactly one of category_names — the single category most directly affected\n'
        '  "adjustment_pct": a number from -25 to 75. Positive = pushes that category above the base '
        "range. Negative = plausibly lowers cost/risk (e.g. flat easy-access site, abundant local labor, "
        "locally-sourced commodity materials). Omit entirely if there's no clear, specific impact — do "
        "not force a mapping just to fill a category.\n"
        '  "rationale": one concrete, plain-language sentence explaining the real-world reasoning.\n\n'
        "Then separately: given the location (if provided), pick exactly one string from "
        'region_tier_options that best fits it, plus a one-sentence "region_note" explaining the pick in '
        "plain terms. If no location was given, or you cannot confidently place it, use "
        f'"{default_region_tier}" and say so in region_note.\n\n'
        'Respond with ONLY a raw JSON object, no markdown, no prose: {"adjustments": [...], '
        '"region_tier": "...", "region_note": "..."}'
    )
    text = call_gemini(system, [{"text": json.dumps(payload, default=str)}], max_tokens=900, model=MODEL_FAST)
    try:
        data = json.loads(clean_json_text(text))
    except json.JSONDecodeError:
        data = {}

    adjustments = []
    for a in data.get("adjustments", []) if isinstance(data, dict) else []:
        if not isinstance(a, dict) or a.get("category") not in CATEGORY_SPLIT:
            continue
        try:
            pct = float(a.get("adjustment_pct", 0))
        except (TypeError, ValueError):
            continue
        pct = max(MIN_CATEGORY_ADJUSTMENT_PCT, min(MAX_CATEGORY_ADJUSTMENT_PCT, pct))
        if pct == 0:
            continue
        risk_type = a.get("risk_type") if a.get("risk_type") in RISK_TYPES else "site_condition"
        adjustments.append({
            "condition": a.get("condition", ""),
            "category": a["category"],
            "adjustment_pct": pct,
            "rationale": a.get("rationale", ""),
            "risk_type": risk_type,
        })

    region_tier = data.get("region_tier") if isinstance(data, dict) else None
    if region_tier not in region_tiers:
        region_tier = default_region_tier
    region_note = (data.get("region_note") if isinstance(data, dict) else "") or "No location provided — using the national average."

    return {
        "adjustments": adjustments,
        "region_tier": region_tier,
        "region_multiplier": region_tiers[region_tier],
        "region_note": region_note,
    }


# ---------------------------------------------------------------- step 2: deterministic ROM estimate

def compute_estimate(project_type: str, sqft: float, currency: str = DEFAULT_CURRENCY, region_multiplier: float = 1.0, adjustments: list = None) -> dict:
    adjustments = adjustments or []
    base_rate_low, base_rate_high = CURRENCIES[currency]["base_rates"][project_type]
    rate_low = base_rate_low * region_multiplier
    rate_high = base_rate_high * region_multiplier
    base_low = sqft * rate_low
    base_high = sqft * rate_high

    adj_by_category = {}
    for a in adjustments:
        adj_by_category.setdefault(a["category"], []).append(a)

    categories = []
    for name, pct in CATEGORY_SPLIT.items():
        cat_low = base_low * pct
        cat_high = base_high * pct
        cat_adjustments = adj_by_category.get(name, [])
        total_pct = sum(a["adjustment_pct"] for a in cat_adjustments)
        total_pct = max(MIN_CATEGORY_ADJUSTMENT_PCT, min(MAX_CATEGORY_ADJUSTMENT_PCT, total_pct))
        adj_low, adj_high = cat_low, cat_high
        if total_pct >= 0:
            adj_low = cat_low * (1 + total_pct / 200)   # half effect on the floor
            adj_high = cat_high * (1 + total_pct / 100)  # full effect on the ceiling
        elif total_pct < 0:
            adj_low = cat_low * (1 + total_pct / 100)
            adj_high = cat_high * (1 + total_pct / 100)
        categories.append({
            "category": name,
            "base_low": round(cat_low, 2),
            "base_high": round(cat_high, 2),
            "low": round(adj_low, 2),
            "high": round(adj_high, 2),
            "adjustment_pct": round(total_pct, 1),
            "adjustment_reasons": [
                {"text": a["rationale"], "risk_type": a.get("risk_type", "site_condition")}
                for a in cat_adjustments if a.get("rationale")
            ],
        })

    subtotal_low = sum(c["low"] for c in categories)
    subtotal_high = sum(c["high"] for c in categories)
    gc_low = subtotal_low * GENERAL_CONDITIONS_RANGE[0]
    gc_high = subtotal_high * GENERAL_CONDITIONS_RANGE[1]
    cont_low = subtotal_low * CONTINGENCY_RANGE[0]
    cont_high = subtotal_high * CONTINGENCY_RANGE[1]

    total_low = subtotal_low + gc_low + cont_low
    total_high = subtotal_high + gc_high + cont_high

    return {
        "project_type": project_type,
        "sqft": sqft,
        "currency": currency,
        "region_multiplier": region_multiplier,
        "base_rate_low": base_rate_low,
        "base_rate_high": base_rate_high,
        "rate_low": round(rate_low, 2),
        "rate_high": round(rate_high, 2),
        "base_low": round(base_low, 2),
        "base_high": round(base_high, 2),
        "categories": categories,
        "general_conditions_low": round(gc_low, 2),
        "general_conditions_high": round(gc_high, 2),
        "contingency_low": round(cont_low, 2),
        "contingency_high": round(cont_high, 2),
        "total_low": round(total_low, 2),
        "total_high": round(total_high, 2),
    }


# ---------------------------------------------------------------- step 3: agent review

def generate_agent_assessment(analysis: dict, estimate: dict, region_note: str = "") -> str:
    applied_adjustments = [
        {"category": c["category"], "adjustment_pct": c["adjustment_pct"], "reasons": c["adjustment_reasons"]}
        for c in estimate["categories"] if c["adjustment_pct"]
    ]
    payload = {
        "project_type": estimate["project_type"],
        "estimated_sqft": estimate["sqft"],
        "region_multiplier": estimate["region_multiplier"],
        "region_note": region_note,
        "scope_summary": analysis.get("scope_summary", ""),
        "notable_conditions": analysis.get("notable_conditions", []),
        "missing_info": analysis.get("missing_info", []),
        "total_estimate_range": [estimate["total_low"], estimate["total_high"]],
        "category_breakdown": estimate["categories"],
        "already_applied_adjustments": applied_adjustments,
    }
    system = (
        "You are a construction estimating agent reviewing a completed ROM (Rough Order of Magnitude) "
        "cost estimate — not raw data, the finished breakdown. The numbers already reflect quantitative "
        "risk adjustments (see already_applied_adjustments — each reason is tagged with a risk_type of "
        "site_condition, labor_market, or material_price) and a regional cost multiplier — do not invent "
        "new percentage shifts or contradict those. Your job: explain, in plain language, what was "
        "already adjusted and why it matters, grouping by risk type where it reads naturally (site "
        "conditions vs. labor market vs. material pricing), then flag anything in notable_conditions or "
        "missing_info that did NOT get a quantitative adjustment but is still worth a human's attention "
        "(e.g. it's genuinely unknowable from a photo and needs a site visit). Reference the actual "
        "category names given, not generic advice. Write: one sentence on overall confidence in this "
        "estimate, then the specific adjustments already applied and their real-world reasoning, then "
        "any additional unquantified risks, then one sentence on the single piece of missing information "
        "that would most improve accuracy. End with one line noting this is a rough order-of-magnitude "
        "estimate for early planning, not a bid or contract price, and that labor/material risk reflects "
        "general typical patterns, not live market data. Plain text only, no markdown headers, no JSON."
    )
    return call_gemini(system, [{"text": json.dumps(payload, default=str)}], max_tokens=700, model=MODEL_SMART)


# ---------------------------------------------------------------- history

def load_history() -> list:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text())
        except json.JSONDecodeError:
            return []
    return []


def save_history(records: list):
    HISTORY_FILE.write_text(json.dumps(records, indent=2, default=str))


def add_to_history(label: str, estimate: dict):
    record = {
        "id": f"est_{int(datetime.now().timestamp()*1000)}",
        "label": label or "Untitled project",
        "created_at": datetime.now().isoformat(),
        "project_type": estimate["project_type"],
        "sqft": float(estimate["sqft"]),
        "currency": estimate.get("currency", DEFAULT_CURRENCY),
        "total_low": float(estimate["total_low"]),
        "total_high": float(estimate["total_high"]),
    }
    history = load_history()
    history.append(record)
    save_history(history)


# ---------------------------------------------------------------- UI helpers

def _format_indian_grouping(n: int) -> str:
    """Format an integer with Indian digit grouping (lakh/crore style):
    last 3 digits, then groups of 2 — e.g. 1234567 -> 12,34,567."""
    negative = n < 0
    n = abs(n)
    s = str(n)
    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        parts = []
        while len(rest) > 2:
            parts.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            parts.insert(0, rest)
        formatted = ",".join(parts) + "," + last3
    return ("-" if negative else "") + formatted


def money(n, currency: str = DEFAULT_CURRENCY) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        n = 0.0
    cfg = CURRENCIES.get(currency, CURRENCIES[DEFAULT_CURRENCY])
    if cfg["grouping"] == "indian":
        return f"{cfg['symbol']}{_format_indian_grouping(round(n))}"
    return f"{cfg['symbol']}{n:,.0f}"


def money_range(low, high, currency: str = DEFAULT_CURRENCY) -> str:
    return f"{money(low, currency)} – {money(high, currency)}"


def _pdf_money(n, currency: str = DEFAULT_CURRENCY) -> str:
    """PDF export uses fpdf2's core Helvetica font, which is Latin-1 only and
    can't render ₹. Use 'Rs.' in the PDF specifically; the live app UI still
    shows the proper ₹ symbol since browsers render Unicode fine."""
    return money(n, currency).replace("₹", "Rs. ")


def _pdf_money_range(low, high, currency: str = DEFAULT_CURRENCY) -> str:
    return f"{_pdf_money(low, currency)} - {_pdf_money(high, currency)}"


def _pdf_safe(text: str) -> str:
    """fpdf2's core fonts are Latin-1 only; swap the few characters this app
    actually uses so the export never crashes on a stray em-dash or curly quote."""
    if not text:
        return ""
    replacements = {
        "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2026": "...", "×": "x", "•": "-",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def generate_pdf_report(label: str, analysis: dict, estimate: dict, assessment: str, risk_region: dict) -> bytes:
    if FPDF is None:
        raise RuntimeError("fpdf2 isn't installed — add it to requirements.txt and reinstall.")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 17)
    pdf.cell(0, 10, "BuildEstimate - Cost Estimate Report", ln=1)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 6, _pdf_safe(f"{label}  |  Generated {datetime.now().strftime('%B %d, %Y')}"), ln=1)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Project summary", ln=1)
    pdf.set_font("Helvetica", "", 10)
    location = risk_region.get("region_tier", "Not specified") if risk_region else "Not specified"
    summary_lines = (
        f"Type: {estimate['project_type']}\n"
        f"Square footage: {estimate['sqft']:,.0f} sq ft\n"
        f"Region: {location}\n\n"
        f"{analysis.get('scope_summary', '')}"
    )
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 5.2, _pdf_safe(summary_lines))
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(217, 123, 41)
    pdf.cell(0, 9, _pdf_safe(f"Total estimate: {_pdf_money_range(estimate['total_low'], estimate['total_high'], estimate['currency'])}"), ln=1)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(2)

    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Category breakdown", ln=1)
    pdf.set_font("Helvetica", "B", 8)
    col_widths = (60, 55, 55, 20)
    headers = ("Category", "Base range", "Adjusted range", "Risk")
    for w, h in zip(col_widths, headers):
        pdf.cell(w, 7, h, border=1)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)
    for c in estimate["categories"]:
        risk_txt = (f"+{c['adjustment_pct']:.0f}%" if c["adjustment_pct"] > 0
                    else f"{c['adjustment_pct']:.0f}%" if c["adjustment_pct"] < 0 else "-")
        row = (
            c["category"],
            _pdf_money_range(c["base_low"], c["base_high"], estimate["currency"]),
            _pdf_money_range(c["low"], c["high"], estimate["currency"]),
            risk_txt,
        )
        for w, val in zip(col_widths, row):
            pdf.cell(w, 6.5, _pdf_safe(str(val)), border=1)
        pdf.ln()
    pdf.ln(3)

    adjusted = [c for c in estimate["categories"] if c["adjustment_pct"]]
    if adjusted:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Why these categories were adjusted", ln=1)
        pdf.set_font("Helvetica", "", 9)
        for c in adjusted:
            sign = "+" if c["adjustment_pct"] > 0 else ""
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(0, 6, _pdf_safe(f"{c['category']} ({sign}{c['adjustment_pct']:.0f}%)"), ln=1)
            pdf.set_font("Helvetica", "", 9)
            for reason in c["adjustment_reasons"]:
                label = RISK_TYPES.get(reason.get("risk_type", "site_condition"), "Site condition")
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(0, 5, _pdf_safe(f"- [{label}] {reason['text']}"))
        pdf.ln(2)

    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "Add-ons", ln=1)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 5.5, _pdf_safe(f"General conditions: {_pdf_money_range(estimate['general_conditions_low'], estimate['general_conditions_high'], estimate['currency'])}"), ln=1)
    pdf.cell(0, 5.5, _pdf_safe(f"Contingency: {_pdf_money_range(estimate['contingency_low'], estimate['contingency_high'], estimate['currency'])}"), ln=1)
    pdf.ln(3)

    if assessment:
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, "Agent risk assessment", ln=1)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, _pdf_safe(assessment))
        pdf.ln(3)

    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(120, 120, 120)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 4.5, _pdf_safe(
        "This is a rough order-of-magnitude (ROM) estimate for early planning purposes only - "
        "typical accuracy is +/-30 to 50%. It is not a bid, quote, or contract price. Base rates "
        "and regional pricing are general approximations based on the model's own knowledge, not "
        "a licensed regional cost index. Verify all figures with a licensed estimator before "
        "relying on them for budgeting or contracts."
    ))

    return bytes(pdf.output())


# ---------------------------------------------------------------- UI

st.title("🏗️ BuildEstimate — AI Construction Cost Agent")
st.caption("Describe a project, add photos or a scope PDF, and get a category-by-category rough order-of-magnitude estimate with an AI agent's risk assessment.")

if not get_api_key():
    st.warning("API key not configured. Add it in Settings before running an estimate.", icon="🔑")

tab_new, tab_history = st.tabs(["New Estimate", "History"])

with tab_new:
    st.subheader("1. Describe the project")
    currency = st.selectbox(
        "Currency",
        options=list(CURRENCIES.keys()),
        index=list(CURRENCIES.keys()).index(DEFAULT_CURRENCY),
        format_func=lambda c: CURRENCIES[c]["label"],
        help="Rates are set separately per currency — not a live exchange-rate conversion.",
    )
    description = st.text_area(
        "Project description",
        height=120,
        placeholder="e.g. Full kitchen remodel in a single-story home, roughly 300 sq ft, removing one interior wall, new cabinets and flooring, existing plumbing/electrical locations reused.",
    )
    location = st.text_input(
        "Project location (optional)",
        placeholder="e.g. Pune, Maharashtra — used only for a rough regional cost adjustment",
    )
    col1, col2 = st.columns(2)
    with col1:
        images = st.file_uploader("Site photos (optional)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
    with col2:
        pdf_file = st.file_uploader("Scope document PDF (optional)", type=["pdf"])

    if st.button("Analyze project", type="primary"):
        if not description.strip() and not images and not pdf_file:
            st.error("Add a description, at least one photo, or a scope PDF first.")
        else:
            with st.spinner("Reading project details…"):
                try:
                    pdf_text = extract_pdf_text(pdf_file.read()) if pdf_file else ""
                    analysis = analyze_project(description, images or [], pdf_text)
                    st.session_state["analysis"] = analysis
                    st.session_state["location"] = location
                    st.session_state["currency"] = currency
                    st.session_state.pop("estimate", None)
                    st.session_state.pop("agent_assessment", None)
                    st.session_state.pop("risk_region", None)
                except Exception as e:  # noqa: BLE001
                    st.error(str(e))

    if "analysis" in st.session_state:
        analysis = st.session_state["analysis"]
        active_currency = st.session_state.get("currency", DEFAULT_CURRENCY)
        st.subheader("2. Confirm project details")
        st.caption(f"The AI's best guess — correct anything before generating the estimate. Currency: {CURRENCIES[active_currency]['label']}.")

        c1, c2 = st.columns(2)
        with c1:
            project_type = st.selectbox(
                "Project type",
                options=PROJECT_TYPES,
                index=PROJECT_TYPES.index(analysis.get("project_type", "Residential remodel")),
            )
        with c2:
            default_sqft = analysis.get("estimated_sqft") or 1000
            sqft = st.number_input("Estimated square footage", min_value=1, value=int(default_sqft), step=50)

        if analysis.get("scope_summary"):
            st.markdown(f"**Scope:** {analysis['scope_summary']}")
        if analysis.get("notable_conditions"):
            st.markdown("**Notable conditions:** " + "; ".join(analysis["notable_conditions"]))
        if analysis.get("missing_info"):
            st.markdown("**Info that would improve accuracy:** " + "; ".join(analysis["missing_info"]))

        label = st.text_input("Label this estimate", value=datetime.now().strftime("%B %Y"))

        if st.button("Generate cost estimate", type="primary"):
            with st.spinner("Assessing site risk, labor market, material pricing, and regional pricing…"):
                try:
                    risk_region = assess_risk_and_region(
                        analysis.get("notable_conditions", []),
                        st.session_state.get("location", ""),
                        analysis.get("scope_summary", ""),
                        project_type,
                        active_currency,
                    )
                except Exception as e:  # noqa: BLE001
                    st.error(str(e))
                    risk_region = None

            if risk_region is not None:
                with st.spinner("Calculating estimate and running agent review…"):
                    try:
                        estimate = compute_estimate(
                            project_type, float(sqft),
                            currency=active_currency,
                            region_multiplier=risk_region["region_multiplier"],
                            adjustments=risk_region["adjustments"],
                        )
                        assessment = generate_agent_assessment(analysis, estimate, risk_region["region_note"])
                        add_to_history(label, estimate)
                        st.session_state["estimate"] = estimate
                        st.session_state["agent_assessment"] = assessment
                        st.session_state["risk_region"] = risk_region
                        st.session_state["_last_label"] = label
                    except Exception as e:  # noqa: BLE001
                        st.error(str(e))

    if "estimate" in st.session_state:
        est = st.session_state["estimate"]
        risk_region = st.session_state.get("risk_region", {})
        st.subheader("3. Estimate")

        c1, c2, c3 = st.columns(3)
        c1.metric("Project type", est["project_type"])
        c2.metric("Square footage", f"{est['sqft']:,.0f} sq ft")
        c3.metric("Total estimate", money_range(est["total_low"], est["total_high"], est["currency"]))

        if risk_region:
            mult = risk_region["region_multiplier"]
            mult_label = f"{mult:.2f}×" + (" (average)" if mult == 1.0 else "")
            st.caption(f"📍 Regional adjustment: **{risk_region['region_tier']}** — {mult_label}. {risk_region['region_note']}")

        st.markdown("#### Category breakdown")
        st.caption("Base range = rate × sqft split. Adjusted range = base, shifted for site conditions, labor market signals, and material price risk — see 'why adjusted' below. Labor/material risk reflects general typical patterns, not a live commodity index or job-market feed.")
        cat_df = pd.DataFrame(est["categories"])
        cat_df["base_range"] = cat_df.apply(lambda r: money_range(r["base_low"], r["base_high"], est["currency"]), axis=1)
        cat_df["adjusted_range"] = cat_df.apply(lambda r: money_range(r["low"], r["high"], est["currency"]), axis=1)
        cat_df["risk"] = cat_df["adjustment_pct"].apply(
            lambda p: (f"+{p:.0f}%" if p > 0 else f"{p:.0f}%") if p else "—"
        )
        chart_df = cat_df.set_index("category")[["low", "high"]]
        st.bar_chart(chart_df)
        st.dataframe(
            cat_df[["category", "base_range", "risk", "adjusted_range"]].rename(columns={
                "category": "Category", "base_range": "Base range", "risk": "Risk adj.", "adjusted_range": "Adjusted range"
            }),
            use_container_width=True, hide_index=True,
        )

        adjusted_rows = [c for c in est["categories"] if c["adjustment_pct"]]
        if adjusted_rows:
            with st.expander("Why these categories were adjusted"):
                for c in adjusted_rows:
                    sign = "+" if c["adjustment_pct"] > 0 else ""
                    st.markdown(f"**{c['category']}** ({sign}{c['adjustment_pct']:.0f}%)")
                    for reason in c["adjustment_reasons"]:
                        icon = {"site_condition": "🏗️", "labor_market": "👷", "material_price": "📦"}.get(reason.get("risk_type", "site_condition"), "🏗️")
                        st.markdown(f"- {icon} *{RISK_TYPES.get(reason.get('risk_type','site_condition'), 'Site condition')}:* {reason['text']}")

        st.markdown("#### Add-ons")
        st.markdown(f"- **General conditions:** {money_range(est['general_conditions_low'], est['general_conditions_high'], est['currency'])}")
        st.markdown(f"- **Contingency:** {money_range(est['contingency_low'], est['contingency_high'], est['currency'])}")

        if "agent_assessment" in st.session_state:
            st.subheader("🤖 Agent's risk assessment")
            st.info(st.session_state["agent_assessment"])

        st.caption("This is a rough order-of-magnitude estimate for early planning, not a bid or contract price. Regional pricing is a general approximation, not a licensed cost index.")

        st.markdown("#### Export")
        try:
            pdf_bytes = generate_pdf_report(
                label=st.session_state.get("_last_label", "Estimate"),
                analysis=st.session_state.get("analysis", {}),
                estimate=est,
                assessment=st.session_state.get("agent_assessment", ""),
                risk_region=risk_region,
            )
            st.download_button(
                "Download PDF report",
                data=pdf_bytes,
                file_name="construction-estimate.pdf",
                mime="application/pdf",
            )
        except Exception as e:  # noqa: BLE001
            st.caption(f"PDF export unavailable: {e}")

with tab_history:
    history = load_history()
    st.subheader(f"Past estimates ({len(history)})")
    if not history:
        st.caption("No estimates yet.")
    else:
        for rec in reversed(history):
            with st.container(border=True):
                cols = st.columns([2, 1, 1, 1])
                cols[0].markdown(f"**{rec['label']}**  \n{rec['created_at'][:10]} · {rec['project_type']}")
                cols[1].metric("Sq ft", f"{rec['sqft']:,.0f}")
                cols[2].metric("Low", money(rec["total_low"], rec.get("currency", DEFAULT_CURRENCY)))
                cols[3].metric("High", money(rec["total_high"], rec.get("currency", DEFAULT_CURRENCY)))
        if st.button("Clear all history"):
            save_history([])
            st.rerun()

st.divider()
st.caption("BuildEstimate — AI Construction Cost Agent")
