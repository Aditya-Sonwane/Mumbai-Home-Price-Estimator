"""Price model: feature building, candidate regressors and the deployable estimator."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import MIN_REGION_LISTINGS, SEED

CATEGORICAL = ["region", "type", "status", "age"]
NUMERIC = ["bhk", "area", "log_area", "area_per_bhk"]
COLUMNS_3 = ["region", "bhk", "area", "log_area", "area_per_bhk"]   # location + size only
COLUMNS_6 = CATEGORICAL + NUMERIC                                  # + type, status, age


class FeatureBuilder:
    """Learns the category levels from training data and turns listings into model features."""

    def fit(self, df: pd.DataFrame):
        counts = df["region"].value_counts()
        self.regions_ = sorted(counts[counts >= MIN_REGION_LISTINGS].index) + ["Other"]
        self.levels_ = {"region": self.regions_}
        for col in ("type", "status", "age"):
            self.levels_[col] = sorted(df[col].unique())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        region = df["region"].where(df["region"].isin(self.regions_), "Other")   # unseen/rare -> "Other"
        out = pd.DataFrame({"region": region, "type": df["type"], "status": df["status"], "age": df["age"],
                            "bhk": df["bhk"].astype(float), "area": df["area"].astype(float)})
        out["log_area"] = np.log(out["area"])
        out["area_per_bhk"] = out["area"] / out["bhk"]
        for col, levels in self.levels_.items():
            out[col] = pd.Categorical(out[col], categories=levels)
        return out


class Regressor:
    """Feature builder + one estimator. Predicts log(price in lakh)."""

    def __init__(self, kind, columns, params=None):
        self.kind, self.columns, self.params = kind, columns, params or {}

    def _make(self):
        if self.kind == "ridge":
            cats = [c for c in CATEGORICAL if c in self.columns]
            nums = [c for c in NUMERIC if c in self.columns]
            return make_pipeline(
                ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cats),
                                   ("n", StandardScaler(), nums)]),
                Ridge(alpha=1.0))
        return HistGradientBoostingRegressor(categorical_features="from_dtype", random_state=SEED, **self.params)

    def _x(self, df):
        X = self.features_.transform(df)[self.columns]
        return X.astype({c: object for c in X.select_dtypes("category")}) if self.kind == "ridge" else X

    def fit(self, df, y):
        self.features_ = FeatureBuilder().fit(df)
        self.model_ = self._make().fit(self._x(df), y)
        return self

    def predict(self, df):
        return self.model_.predict(self._x(df))


class PriceEstimator:
    """What the app uses: a fitted regressor plus an honest uncertainty band."""

    def __init__(self, regressor: Regressor, residual_quantiles):
        self.regressor = regressor
        self.low_shift, self.high_shift = residual_quantiles     # 10% / 90% of out-of-sample log errors

    @property
    def regions(self):
        return self.regressor.features_.regions_

    def estimate(self, region, property_type, bhk, area, status, age) -> dict:
        row = pd.DataFrame([{"region": region, "type": property_type, "bhk": bhk, "area": area,
                             "status": status, "age": age}])
        log_price = float(self.regressor.predict(row)[0])
        price = float(np.exp(log_price))
        return {"price_lakh": price, "low_lakh": float(np.exp(log_price + self.low_shift)),
                "high_lakh": float(np.exp(log_price + self.high_shift)),
                "per_sqft": price * 1e5 / area}
