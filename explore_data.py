# Junho Lee (utg2ue)
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockQuotesRequest


load_dotenv()

api_key = os.getenv("ALPACA_API_KEY")
secret_key = os.getenv("ALPACA_SECRET_KEY")

client = StockHistoricalDataClient(
    api_key,
    secret_key
)

request_params = StockQuotesRequest(
    symbol_or_symbols="SPY",
    start=datetime(2026, 8, 7, 14, 30, tzinfo=timezone.utc),
    end=datetime(2026, 8, 7, 14, 31, tzinfo=timezone.utc),
)

quotes = client.get_stock_quotes(request_params)

df = quotes.df

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST 20 SPY QUOTES:")
print(df.head(20).to_string())