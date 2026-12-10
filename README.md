#  Transfer Value Analytics — Football Scouting Model

An end-to-end data science project that scrapes player data from Transfermarkt to answer a multi-million dollar question: **Is a player's transfer fee actually justified by their on-pitch performance?**

##  The Problem
Clubs routinely overpay for established names and undervalue productive players in smaller leagues. This project combines player demographics (age, position, league) with real season performance data (goals, assists, minutes played) to predict a player's market value tier (Low, Medium, High) and identify "hidden gems."

##  Tech Stack
- **Web Scraping:** `cloudscraper`, `BeautifulSoup` (Bypassed Cloudflare anti-bot protections)
- **Data Processing:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn` (Random Forest Classifier & Regressor)
- **Dashboard:** `Streamlit`, `Plotly`

##  Repository Structure
- `notebooks/` — The full data pipeline (Scraping, Cleaning, NumPy Analysis, EDA).
- `app.py` — The interactive Streamlit dashboard (Project Oracle).
- `data/` — Raw and processed datasets.
- `models/` — Trained `.joblib` model files.

##  View the Project
- **View the Jupyter Notebook:** [Click here](notebooks/Football%20Player%20Market%20Value%20Analysis.html)
- **Source Code:** [Click here](notebooks/Football%20Player%20Market%20Value%20Analysis.ipynb)
