# 🏠 Mumbai Home Price Estimator

Describe a home in Mumbai (locality, type, BHK, area, status, listing) and get an estimated price with a
likely range. Built with scikit-learn and Streamlit.

![Mumbai Home Price Estimator](docs/screenshot.png)

## Quick start

```bash
git clone https://github.com/<your-username>/mumbai-home-price-estimator.git
cd mumbai-home-price-estimator
pip install -r requirements.txt
streamlit run app.py
```

The trained model is included. To retrain (about a minute): `python train.py`

## Inputs and output

| Input | Options |
|---|---|
| Locality | 95 localities across Mumbai, Thane, Navi Mumbai and nearby areas |
| Property type | Apartment, Studio Apartment, Villa / House |
| Bedrooms | 1 to 6 BHK |
| Area | square feet |
| Construction status | Ready to move, Under construction |
| Listing | New, Resale, Not sure |

Output: estimated price (₹ Lakh / Crore), a likely range, and price per sq ft.

## Data

**Mumbai House Prices** by Dravid Vaishnav on
[Kaggle](https://www.kaggle.com/datasets/dravidvaishnav/mumbai-house-prices). The listings were
originally scraped from **Makaan.com**. They are online **asking prices**, not registered sale values.

| | Rows |
|---|---|
| Raw listings | 76,038 |
| After removing duplicates | 55,725 |
| Used for modelling (after cleaning) | 55,141 |

> **Data age.** The dataset was published on Kaggle in early 2023, so prices are not 2025 prices.
> To use newer data, point the trainer at any CSV with the same nine columns
> (`bhk, type, locality, area, price, price_unit, region, status, age`):
> `python train.py --data path/to/new_listings.csv`

Cleaning (`src/data.py`): prices converted to lakh, duplicate listings removed, implausible sizes
dropped, rare property types grouped, and listings whose price per sq ft is far out of line with their
locality (typing errors) removed.

## Model

Gradient boosting that predicts log(price), using locality, property type, BHK, area, construction
status, listing type and area per bedroom. Localities with fewer than 30 listings are grouped as
"Other". The likely range is the 10th to 90th percentile of out-of-sample errors.

### Overfitting and underfitting checks

The same housing project appears in many listings, so a random train/test split lets a model
"peek" at the project it is tested on. Every score below therefore comes from **whole localities held
out** (grouped cross-validation, and a test set of localities never seen in training).

`train.py` trains 9 candidates and labels each one:

- **Underfit:** cross-validated R² is below 0.85, or more than 0.02 behind the best candidate.
- **Overfit:** training R² exceeds cross-validated R² by more than 0.025.

| Candidate | Train R² | CV R² | Gap | Typical error | Verdict |
|---|---|---|---|---|---|
| Linear, 3 inputs | 0.917 | 0.909 | +0.008 | 14.2% | ok (baseline) |
| Boosting, too simple | 0.894 | 0.884 | +0.010 | 15.6% | **underfit** |
| Boosting, too complex | 0.955 | 0.920 | +0.035 | 12.5% | **overfit** |
| Boosting, balanced A | 0.948 | 0.922 | +0.026 | 12.6% | **overfit** |
| Boosting, balanced D (selected) | 0.943 | 0.923 | +0.020 | 12.6% | ok |

The best candidate that is neither underfit nor overfit is selected.

### Results on the test set (8,217 listings from unseen localities)

| Metric | 3-input baseline | Final model |
|---|---|---|
| Typical error (median) | 14.4% | **12.3%** |
| Estimates within ±20% of the listed price | 65.4% | **70.6%** |
| R² (log price) | 0.911 | **0.926** |
| Listings inside the "likely range" (target 80%) | | 81.5% |

Asking prices depend on things the data does not contain (floor, view, exact building, negotiation),
so a typical error of about 12% is expected. Treat the estimate as a guide, not a valuation.

## Project structure

```
├── app.py                 # Streamlit app
├── train.py               # cleaning, model comparison, diagnosis, evaluation, export
├── src/
│   ├── config.py          # paths and constants
│   ├── data.py            # loading and cleaning
│   └── model.py           # features, regressors, price estimator
├── data/mumbai_house_prices.csv
├── models/                # model.joblib, metrics.json
└── tests/                 # pytest suite (data, model, app)
```

## Tests

```bash
pip install pytest
pytest
```

## Deploy

Push to GitHub and create an app on [Streamlit Community Cloud](https://streamlit.io/cloud) pointing
to `app.py`. If the saved model does not match the server's scikit-learn version, the app retrains
itself on first start.

## Credits

Data: Dravid Vaishnav (Kaggle); listings originate from Makaan.com. Check the Kaggle page for the data's terms of use before redistributing it.
