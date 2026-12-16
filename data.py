import pandas as pd


def load_data(path="data/H2.csv"):
    df = pd.read_csv(path)

    # Text columns are padded with spaces in H2.csv. Works on pandas 2 (object dtype)
    # and pandas 3 (str dtype). Milestone 1 used select_dtypes(include="str"),
    # which raises a TypeError on pandas 2.
    text_cols = [c for c in df.columns
                 if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip().where(df[col].notna())

    df["Agent"] = df["Agent"].replace("NULL", "None")
    df["Company"] = df["Company"].replace("NULL", "None")

    return df


def clean_data(df, verbose=True):
    """Remove invalid rows using fixed rules (same rules for every task)."""
    before = len(df)

    # Bookings with zero guests are invalid
    guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
    df = df[guests > 0]

    # One entry error (ADR = 5,400; next highest is 510)
    df = df[df["ADR"] <= 1000]

    # These columns reveal the answer (data leakage)
    df = df.drop(columns=["ReservationStatus", "ReservationStatusDate"])

    # Fill missing values (4 rows Children, 24 rows Country)
    df = df.assign(Children=df["Children"].fillna(0), Country=df["Country"].fillna("Unknown"))

    if verbose:
        print(f"Rows: {before} -> {len(df)} (removed {before - len(df)})")
    return df.reset_index(drop=True)
