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

## Cost model — the actual numbers used

Base rates (national ballpark, $ per sq ft):
| Project type | Low | High |
|---|---|---|
| Residential remodel | $100 | $250 |
| Residential new construction | $150 | $400 |
| Commercial — standard | $100 | $250 |
| Commercial — specialty/high-finish | $250 | $450 |
| Light industrial / warehouse | $80 | $180 |

Category split (% of base construction cost):
Site Work & Excavation 8% · Foundation 10% · Framing & Structure 18% ·
Exterior 15% · MEP 22% · Interior Finishes 18% · Other 9%

Plus general conditions (5-10%) and contingency (10-20%) on top.

## Known limitations (worth stating upfront if asked)

- Rates are national ballpark figures, not live regional pricing data —
  real estimating software pulls from regional cost databases or material
  distributor APIs, which is out of scope for a free-tier demo.
- This produces a ROM (early planning) estimate, not a bid-ready number.
- Square footage is an AI best-guess from what's provided — always
  user-confirmed before calculation, never silently trusted.
- No blueprint/CAD takeoff — this reads photos and text descriptions, not
  scaled architectural drawings.
