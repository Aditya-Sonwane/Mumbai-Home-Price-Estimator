import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_PATH, REQUIRED_COLUMNS
from src.data import clean, load_raw


@pytest.fixture(scope="module")
def cleaned():
    return clean(load_raw())


def test_dataset_is_large_and_indian_listing_schema(cleaned):
    df, report = cleaned
    assert report["raw_rows"] >= 5000
    assert report["clean_rows"] >= 5000
    assert not df.isna().any().any()
    assert not df.duplicated().any()
    assert set(REQUIRED_COLUMNS) - {"price", "price_unit"} <= set(df.columns)
    assert (df["price_lakh"] > 0).all()


def test_missing_columns_are_reported():
    with pytest.raises(ValueError):
        clean_input = load_raw().drop(columns=["region"])
        clean_input.to_csv("/tmp/bad.csv", index=False)
        load_raw("/tmp/bad.csv")


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


def est(model, **kw):
    base = dict(region="Andheri West", property_type="Apartment", bhk=2, area=750, status="Ready to move",
                age="Resale")
    return model.estimate(**{**base, **kw})


def test_estimate_is_consistent(model):
    r = est(model)
    assert r["low_lakh"] < r["price_lakh"] < r["high_lakh"]
    assert np.isclose(r["per_sqft"], r["price_lakh"] * 1e5 / 750)


def test_bigger_homes_cost_more(model):
    assert est(model, area=500)["price_lakh"] < est(model, area=900)["price_lakh"] < est(model, area=1500)["price_lakh"]


def test_location_matters(model):
    assert est(model, region="Thane West")["price_lakh"] < est(model)["price_lakh"]


def test_unknown_region_does_not_crash(model):
    assert est(model, region="Some Place Not In Data")["price_lakh"] > 0
