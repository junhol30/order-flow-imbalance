# Junho Lee (utg2ue)
import os
from datetime import datetime, timezone

import pandas as pd
import statsmodels.api as sm
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockQuotesRequest


# --------------------------------------------------
# 1. LOAD API KEYS AND CONNECT TO ALPACA
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")

client = StockHistoricalDataClient(
    api_key,
    secret_key,
)


# --------------------------------------------------
# 2. CALCULATE ONE OFI EVENT
# --------------------------------------------------

def calculate_ofi_event(
    prev_bid_price,
    prev_bid_size,
    prev_ask_price,
    prev_ask_size,
    bid_price,
    bid_size,
    ask_price,
    ask_size,
):
    bid_contribution = 0.0
    ask_contribution = 0.0

    # BID SIDE
    if bid_price >= prev_bid_price:
        bid_contribution += bid_size

    if bid_price <= prev_bid_price:
        bid_contribution -= prev_bid_size

    # ASK SIDE
    if ask_price <= prev_ask_price:
        ask_contribution -= ask_size

    if ask_price >= prev_ask_price:
        ask_contribution += prev_ask_size

    return bid_contribution + ask_contribution


# --------------------------------------------------
# 3. ANALYZE ONE DAY
# --------------------------------------------------

def analyze_day(name, start_time, end_time):

    print(f"\nDownloading: {name}...")

    request_params = StockQuotesRequest(
        symbol_or_symbols="SPY",
        start=start_time,
        end=end_time,
    )

    quotes = client.get_stock_quotes(request_params)
    df = quotes.df.reset_index()

    print(f"Quote events: {len(df):,}")

    if len(df) < 2:
        print(f"Not enough data for {name}")
        return None

    # --------------------------------------------------
    # CALCULATE EVENT-LEVEL OFI
    # --------------------------------------------------

    ofi_values = [0.0]

    for i in range(1, len(df)):
        previous_row = df.iloc[i - 1]
        current_row = df.iloc[i]

        ofi = calculate_ofi_event(
            prev_bid_price=previous_row["bid_price"],
            prev_bid_size=previous_row["bid_size"],
            prev_ask_price=previous_row["ask_price"],
            prev_ask_size=previous_row["ask_size"],
            bid_price=current_row["bid_price"],
            bid_size=current_row["bid_size"],
            ask_price=current_row["ask_price"],
            ask_size=current_row["ask_size"],
        )

        ofi_values.append(ofi)

    df["ofi_event"] = ofi_values

    # Mid-price
    df["mid_price"] = (
        df["bid_price"] + df["ask_price"]
    ) / 2

    # --------------------------------------------------
    # AGGREGATE INTO 1-SECOND INTERVALS
    # --------------------------------------------------

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp")

    second_data = df.resample("1s").agg(
        ofi=("ofi_event", "sum"),
        mid_price_start=("mid_price", "first"),
        mid_price_end=("mid_price", "last"),
        quote_count=("ofi_event", "count"),
    )

    second_data["price_change"] = (
        second_data["mid_price_end"]
        - second_data["mid_price_start"]
    )

    second_data = second_data.dropna().copy()

    # --------------------------------------------------
    # SAME-SECOND REGRESSION
    # --------------------------------------------------

    X = sm.add_constant(second_data[["ofi"]])
    y = second_data["price_change"]

    same_model = sm.OLS(y, X).fit()

    same_corr = second_data["ofi"].corr(
        second_data["price_change"]
    )

    # --------------------------------------------------
    # FORWARD PRICE CHANGES
    # --------------------------------------------------

    second_data["current_price"] = second_data["mid_price_end"]

    for horizon in [1, 2, 5]:
        second_data[f"forward_change_{horizon}s"] = (
            second_data["current_price"].shift(-horizon)
            - second_data["current_price"]
        )

    # --------------------------------------------------
    # STORE SAME-SECOND RESULTS
    # --------------------------------------------------

    results = {
        "day": name,
        "quote_events": len(df),
        "seconds": len(second_data),
        "same_corr": same_corr,
        "same_r2": same_model.rsquared,
        "same_beta": same_model.params["ofi"],
        "same_p": same_model.pvalues["ofi"],
    }

    # --------------------------------------------------
    # FORWARD REGRESSIONS
    # --------------------------------------------------

    for horizon in [1, 2, 5]:

        target = f"forward_change_{horizon}s"

        clean_data = second_data[
            ["ofi", target]
        ].dropna()

        X_forward = sm.add_constant(
            clean_data[["ofi"]]
        )

        y_forward = clean_data[target]

        forward_model = sm.OLS(
            y_forward,
            X_forward
        ).fit()

        results[f"{horizon}s_corr"] = (
            clean_data["ofi"].corr(clean_data[target])
        )

        results[f"{horizon}s_r2"] = (
            forward_model.rsquared
        )

        results[f"{horizon}s_p"] = (
            forward_model.pvalues["ofi"]
        )

    print(f"Finished: {name}")

    return results


# --------------------------------------------------
# 4. DEFINE DAYS
#
# Each period = 10:30 AM - 11:00 AM EDT
#              = 14:30 - 15:00 UTC
# --------------------------------------------------

days = [
    (
        "2026-08-03",
        datetime(2026, 8, 3, 14, 30, tzinfo=timezone.utc),
        datetime(2026, 8, 3, 15, 0, tzinfo=timezone.utc),
    ),
    (
        "2026-08-04",
        datetime(2026, 8, 4, 14, 30, tzinfo=timezone.utc),
        datetime(2026, 8, 4, 15, 0, tzinfo=timezone.utc),
    ),
    (
        "2026-08-05",
        datetime(2026, 8, 5, 14, 30, tzinfo=timezone.utc),
        datetime(2026, 8, 5, 15, 0, tzinfo=timezone.utc),
    ),
    (
        "2026-08-06",
        datetime(2026, 8, 6, 14, 30, tzinfo=timezone.utc),
        datetime(2026, 8, 6, 15, 0, tzinfo=timezone.utc),
    ),
    (
        "2026-08-07",
        datetime(2026, 8, 7, 14, 30, tzinfo=timezone.utc),
        datetime(2026, 8, 7, 15, 0, tzinfo=timezone.utc),
    ),
]


# --------------------------------------------------
# 5. RUN ALL DAYS
# --------------------------------------------------

all_results = []

for name, start_time, end_time in days:

    result = analyze_day(
        name,
        start_time,
        end_time,
    )

    if result is not None:
        all_results.append(result)


# --------------------------------------------------
# 6. CREATE RESULTS TABLE
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

columns_to_show = [
    "day",
    "quote_events",
    "seconds",
    "same_corr",
    "same_r2",
    "same_beta",
    "same_p",
    "1s_corr",
    "1s_r2",
    "1s_p",
    "2s_corr",
    "2s_r2",
    "2s_p",
    "5s_corr",
    "5s_r2",
    "5s_p",
]

results_df = results_df[columns_to_show]


# --------------------------------------------------
# 7. PRINT RESULTS
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)

print("\n")
print("=" * 100)
print("MULTI-DAY OFI RESULTS")
print("=" * 100)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


# --------------------------------------------------
# 8. PRINT SUMMARY
# --------------------------------------------------

print("\n")
print("=" * 100)
print("AVERAGE ACROSS DAYS")
print("=" * 100)

print(f"Days tested: {len(results_df)}")

print(
    f"Average same-second correlation: "
    f"{results_df['same_corr'].mean():.4f}"
)

print(
    f"Average same-second R-squared: "
    f"{results_df['same_r2'].mean():.4f}"
)

print(
    f"Average OFI coefficient: "
    f"{results_df['same_beta'].mean():.8f}"
)

print(
    f"Average 1-second forward R-squared: "
    f"{results_df['1s_r2'].mean():.4f}"
)

print(
    f"Average 2-second forward R-squared: "
    f"{results_df['2s_r2'].mean():.4f}"
)

print(
    f"Average 5-second forward R-squared: "
    f"{results_df['5s_r2'].mean():.4f}"
)


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

results_df.to_csv(
    "multi_day_results.csv",
    index=False,
)

print("\nResults saved to multi_day_results.csv")