# Denny Alappattu | Data Science & Machine Learning

A modern Streamlit portfolio and initial dashboard shell for hosting machine learning projects. The first featured application is a prototype Live Fuel Moisture Content (LFMC) dashboard.

## Included

- **Home** — professional introduction and featured work
- **About Me** — background, expertise, tools, and interests
- **ML Projects** — filterable project portfolio
- **LFMC Dashboard** — responsive prototype map, trend chart, site comparison, filters, table, and CSV download
- **Contact** — professional contact layout and non-transmitting draft form
- Custom navy/white visual system, responsive cards, sidebar navigation, and Streamlit theme

> The LFMC dashboard uses deterministic synthetic data. It is a UI prototype only and is not suitable for operational or fire-weather decisions.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL shown by Streamlit, typically `http://localhost:8501`.

## Customize profile details

Edit the `SITE` dictionary near the top of `app.py` to add your email, LinkedIn profile, and GitHub profile.

## Connect the production LFMC workflow later

The integration point is the LFMC data layer in `app.py`:

1. Replace `load_demo_lfmc_predictions()` with a database or file-backed loader.
2. Keep inference separate from the web app; schedule data retrieval, preprocessing, and model inference externally.
3. Return a table with the dashboard schema: `site`, `region`, `latitude`, `longitude`, `vegetation`, `date`, and `predicted_lfmc`.
4. Replace the prototype `classify_lfmc()` display bands with scientifically validated thresholds.
5. Add model version, data freshness, uncertainty, and pipeline health metadata.

A practical next-phase structure could be:

```text
src/
├── data_ingestion.py
├── preprocessing.py
├── inference.py
├── storage.py
└── monitoring.py
```

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. In Streamlit Community Cloud, create an app from the repository.
3. Set the main file path to `app.py`.
4. Add any future API/database credentials through Streamlit Secrets rather than committing them to source control.

## Project structure

```text
denny_ml_website/
├── .streamlit/
│   └── config.toml
├── app.py
├── README.md
└── requirements.txt
```
