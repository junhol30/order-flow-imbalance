# Junho Lee (utg2ue)
import os
from datetime import datetime, timezone
import statsmodels.api as sm
import pandas as pd
from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockQuotesRequest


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
# 1. LOAD API KEYS
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")

client = StockHistoricalDataClient(
    api_key,
    secret_key,
)


# --------------------------------------------------
# 2. DOWNLOAD A SMALL REAL SPY SAMPLE
# --------------------------------------------------

request_params = StockQuotesRequest(
    symbol_or_symbols="SPY",
    start=datetime(2026, 8, 7, 14, 30, tzinfo=timezone.utc),
    end=datetime(2026, 8, 7, 15, 0, tzinfo=timezone.utc),
)

quotes = client.get_stock_quotes(request_params)

df = quotes.df.reset_index()


# --------------------------------------------------
# 3. CALCULATE OFI FOR EVERY CONSECUTIVE QUOTE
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


# --------------------------------------------------
# 4. ADD OFI TO THE DATAFRAME
# --------------------------------------------------

df["ofi_event"] = ofi_values


# --------------------------------------------------
# 5. CALCULATE MID-PRICE
# --------------------------------------------------

df["mid_price"] = (
    df["bid_price"] + df["ask_price"]
) / 2


# --------------------------------------------------
# 6. SHOW THE FIRST 20 ROWS
# --------------------------------------------------

columns_to_show = [
    "timestamp",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "ofi_event",
    "mid_price",
]

print(
    df[columns_to_show]
    .head(20)
    .to_string(index=False)
)

print()
print("Number of quote events:", len(df))
print("Total OFI over sample:", df["ofi_event"].sum())

# --------------------------------------------------
# 7. AGGREGATE OFI INTO 1-SECOND BUCKETS
# --------------------------------------------------

# Make sure timestamp is recognized as datetime data
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Use timestamp as the DataFrame index
df = df.set_index("timestamp")

# Combine all quote events occurring within each second
second_data = df.resample("1s").agg(
    ofi=("ofi_event", "sum"),
    mid_price_start=("mid_price", "first"),
    mid_price_end=("mid_price", "last"),
    quote_count=("ofi_event", "count"),
)

# Calculate how much the mid-price changed during each second
second_data["price_change"] = (
    second_data["mid_price_end"]
    - second_data["mid_price_start"]
)

# Remove seconds with missing data
second_data = second_data.dropna()

# Display results
print("\n1-SECOND AGGREGATED DATA:")
print(second_data.head(20).to_string())

print("\nNumber of 1-second intervals:", len(second_data))

# --------------------------------------------------
# 8. TEST OFI VS. SAME-SECOND PRICE CHANGE
# --------------------------------------------------

correlation = second_data["ofi"].corr(
    second_data["price_change"]
)

print("\nCorrelation between OFI and price change:")
print(correlation)


# --------------------------------------------------
# 9. LINEAR REGRESSION
# --------------------------------------------------

X = second_data[["ofi"]]
y = second_data["price_change"]

# Adds the intercept (alpha) to the model
X = sm.add_constant(X)

model = sm.OLS(y, X).fit()

print("\nREGRESSION RESULTS:")
print(model.summary())

# --------------------------------------------------
# 10. CREATE FORWARD PRICE CHANGES
# --------------------------------------------------

# Current price = mid-price at the end of the current second
second_data["current_price"] = second_data["mid_price_end"]

# Future cumulative price changes
second_data["forward_change_1s"] = (
    second_data["current_price"].shift(-1)
    - second_data["current_price"]
)

second_data["forward_change_2s"] = (
    second_data["current_price"].shift(-2)
    - second_data["current_price"]
)

second_data["forward_change_5s"] = (
    second_data["current_price"].shift(-5)
    - second_data["current_price"]
)


# --------------------------------------------------
# 11. PREDICTIVE REGRESSION FUNCTION
# --------------------------------------------------

def run_predictive_regression(data, target, horizon):

    clean_data = data[["ofi", target]].dropna()

    X = clean_data[["ofi"]]
    y = clean_data[target]

    X = sm.add_constant(X)

    model = sm.OLS(y, X).fit()

    correlation = clean_data["ofi"].corr(clean_data[target])

    print(f"\n{'=' * 50}")
    print(f"{horizon}-SECOND FORWARD PRICE CHANGE")
    print(f"{'=' * 50}")

    print(f"Observations: {len(clean_data)}")
    print(f"Correlation: {correlation:.4f}")
    print(f"OFI coefficient: {model.params['ofi']:.8f}")
    print(f"R-squared: {model.rsquared:.4f}")
    print(f"P-value: {model.pvalues['ofi']:.6f}")


# --------------------------------------------------
# 12. RUN FORWARD TESTS
# --------------------------------------------------

run_predictive_regression(
    second_data,
    "forward_change_1s",
    1
)

run_predictive_regression(
    second_data,
    "forward_change_2s",
    2
)

run_predictive_regression(
    second_data,
    "forward_change_5s",
    5
)