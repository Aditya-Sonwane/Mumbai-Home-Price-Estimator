"""Loading and cleaning of the listings data."""
import numpy as np
import pandas as pd

from .config import (AREA_PER_BHK_RANGE, AREA_RANGE, BHK_RANGE, DATA_PATH, MIN_TYPE_LISTINGS, OUTLIER_SIGMAS,
                     REQUIRED_COLUMNS, TYPE_GROUPS, UNIT_TO_LAKH)


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"The data file is missing these columns: {missing}")
    return df


def clean(raw: pd.DataFrame):
    """Turn raw listings into a modelling table. Returns (table, report).

    Steps: price to lakh, drop duplicate listings, keep plausible sizes, group rare property types,
    drop listings whose price per sq ft is wildly out of line with their region (typing errors).
    """
    df = raw[REQUIRED_COLUMNS].dropna().copy()
    for col in ("type", "locality", "region", "status", "age", "price_unit"):
        df[col] = df[col].astype(str).str.strip()
    df = df[df["price_unit"].isin(UNIT_TO_LAKH)]
    df["price_lakh"] = df["price"].astype(float) * df["price_unit"].map(UNIT_TO_LAKH)
    df = df.drop(columns=["price", "price_unit"])
    report = {"raw_rows": int(len(raw))}

    df = df.drop_duplicates()                      # the same listing scraped more than once
    report["unique_rows"] = int(len(df))

    df["type"] = df["type"].replace(TYPE_GROUPS)
    df = df.drop_duplicates()                      # grouping types can create new duplicates
    keep_types = df["type"].value_counts()
    df = df[df["type"].isin(keep_types[keep_types >= MIN_TYPE_LISTINGS].index)]
    df = df[df["bhk"].between(*BHK_RANGE) & df["area"].between(*AREA_RANGE) & (df["price_lakh"] > 0)]
    df = df[(df["area"] / df["bhk"]).between(*AREA_PER_BHK_RANGE)]

    # price per sq ft relative to the region's usual level (robust: median + MAD)
    log_ppsf = np.log(df["price_lakh"] * 1e5 / df["area"])
    size = df.groupby("region")["region"].transform("size")
    centre = np.where(size >= 20, log_ppsf.groupby(df["region"]).transform("median"), log_ppsf.median())
    resid = log_ppsf - centre
    sigma = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    df = df[np.abs(resid) <= OUTLIER_SIGMAS * sigma].reset_index(drop=True)
    report["clean_rows"] = int(len(df))
    return df, report
