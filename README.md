# BuildEstimate — AI Construction Cost Agent

A Streamlit app: describe a construction project (text, photos, and/or a
scope PDF), and get a transparent, category-by-category Rough Order of
Magnitude (ROM) cost estimate, plus an AI agent's risk assessment
identifying which line items carry the most uncertainty and why.

Runs on **Google's Gemini API free tier** — no cost to run or demo.

## How it works

1. **Describe the project.** Text description, optional site photos
   (Gemini reads them directly), optional scope-document PDF.
2. **AI extracts project type, estimated square footage, and notable
   conditions** (things visible in photos or mentioned in text that could
   affect cost — sloped terrain, existing structure to demolish, etc.) —
   you confirm or correct these before anything is calculated.
3. **Deterministic cost calculation**, not left to the AI to guess numbers:
   a base $/sqft rate (by project type) times square footage, split across
   categories by standard industry percentage allocation, plus general
   conditions and contingency. This is the correct, honest method for a
   ROM estimate when you don't have a full quantity takeoff — the accuracy
   class real estimators call "Class 5," typically ±30-50%.
4. **AI agent review**: given the finished estimate and the noted
   conditions, the agent identifies specific line items most likely to run
   over the range and why — e.g. excavation cost being highly sensitive to
   soil type, which usually isn't knowable from a photo alone — and names
   the single piece of missing information that would most improve
   accuracy. This is the genuinely agentic step: independent judgment on
   a finished analysis, not just data extraction.

## Run it locally

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# edit .streamlit/secrets.toml and paste your real Gemini API key
streamlit run app.py
```

### Get a free Gemini API key
1. Go to **aistudio.google.com**, sign in with any Google account.
2. Click **"Get API key"** → **"Create API key"**.
3. Copy it (starts with `AIza...`) — no credit card needed.
4. Paste into `.streamlit/secrets.toml`.

## Deploy so anyone can open a link

1. Push this folder to a new GitHub repo (`.streamlit/secrets.toml` is
   excluded by `.gitignore` — only the `.example` file should be committed).
2. Go to **share.streamlit.io** → New app → connect the repo → main file
   `app.py`.
3. Advanced settings → Secrets → paste `GEMINI_API_KEY = "..."` → Deploy.

## Currency & regional pricing

Defaults to **INR (₹)**, with USD available from the same dropdown. This is
**not** a live exchange-rate conversion — Indian construction economics
(labor, material sourcing, code requirements) are structurally different
from US rates, so each currency has its own base-rate table:

INR base rates (₹ per sq ft) — grounded in 2026 Indian market reporting;
commercial/industrial figures are broader estimates since public per-sq-ft
data is sparser for those categories in India:
| Project type | Low | High |
|---|---|---|
| Residential remodel | ₹800 | ₹2,000 |
| Residential new construction | ₹1,500 | ₹3,200 |
| Commercial — standard | ₹1,800 | ₹3,500 |
| Commercial — specialty/high-finish | ₹3,200 | ₹6,000 |
| Light industrial / warehouse | ₹1,000 | ₹2,000 |

USD base rates (national ballpark, $ per sq ft):
| Project type | Low | High |
|---|---|---|
| Residential remodel | $100 | $250 |
| Residential new construction | $150 | $400 |
| Commercial — standard | $100 | $250 |
| Commercial — specialty/high-finish | $250 | $450 |
| Light industrial / warehouse | $80 | $180 |

On top of the base rate, an optional location gets classified into a
regional cost tier (e.g. Metro vs Tier-2/3 for India, coastal-metro vs rural
for the US) and applied as a multiplier — again a general approximation,
not a licensed regional cost index.

## Cost model — category split & risk adjustment

Category split (% of base construction cost):
Site Work & Excavation 8% · Foundation 10% · Framing & Structure 18% ·
Exterior 15% · MEP 22% · Interior Finishes 18% · Other 9%

Three distinct risk sources are detected and quantitatively applied to
specific categories — tagged so the UI and PDF can show which is which:
- **Site condition** — from the description/photos (sloped or rocky
  terrain, existing demolition needed, restricted access), mapped to the
  category it actually affects (usually Site Work & Excavation).
- **Labor market** — from the location and project type/scale (e.g. a
  remote/rural site implies scarce skilled trades; a high-demand metro
  implies competitive labor pricing), applied to labor-intensive categories
  (Framing & Structure, MEP).
- **Material price** — from the project type and scope summary, when
  materials implied by the project (steel, lumber, copper, imported
  fixtures) fall into categories with typical price volatility.

Each shows up as a quantified % shift on the specific category (e.g. Site
Work & Excavation +30%) rather than just being mentioned in prose — this is
what the agent's risk review is actually reviewing, and why the numbers and
the write-up never contradict each other.

Plus general conditions (5-10%) and contingency (10-20%) on top.

## Known limitations (worth stating upfront if asked)

- Rates are ballpark figures per currency, not live regional pricing data —
  real estimating software pulls from regional cost databases or material
  distributor APIs, which is out of scope for a free-tier demo.
- This produces a ROM (early planning) estimate, not a bid-ready number.
- Square footage is an AI best-guess from what's provided — always
  user-confirmed before calculation, never silently trusted.
- No blueprint/CAD takeoff — this reads photos and text descriptions, not
  scaled architectural drawings.
- Labor-market and material-price risk are based on the model's general
  knowledge of typical patterns (e.g. remote areas often have scarce skilled
  trades, steel/lumber are typically volatile commodities) — not a live
  job-market feed or commodity price index. Treated as a risk signal to
  investigate, not a forecast.
- No third-party API keys required beyond Gemini — there is no Apify or
  other integration in this project.
