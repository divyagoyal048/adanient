
# FINANCIAL ENGINEERING - PYTHON BACKTEST
# Stock: Adani Enterprises Ltd. (ADANIENT.NS)
# Strategy: 10-Day SMA vs 30-Day SMA Crossover
# Import required libraries

import yfinance as yf
import pandas as pd
import numpy as np



# STEP 1: DOWNLOAD LAST 6 MONTHS OF DAILY OHLC DATA
ticker = "ADANIENT.NS"

data = yf.download(
    ticker,
    period="6mo",
    interval="1d",
    auto_adjust=False
)

# If yfinance returns multi-level column names,
# keep only the OHLCV columns for our stock

if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

# Display first 5 rows

print("\nFirst 5 rows of stock data:")
print(data[["Open", "High", "Low", "Close"]].head())



# STEP 2: CALCULATE 10-DAY AND 30-DAY SMA


data["SMA_10"] = data["Close"].rolling(window=10).mean()
data["SMA_30"] = data["Close"].rolling(window=30).mean()



# STEP 3: GENERATE BUY AND SELL SIGNALS


# Buy Signal:
# 10-day SMA crosses ABOVE 30-day SMA

data["Buy Signal"] = (
    (data["SMA_10"] > data["SMA_30"]) &
    (data["SMA_10"].shift(1) <= data["SMA_30"].shift(1))
)

# Sell Signal:
# 10-day SMA crosses BELOW 30-day SMA

data["Sell Signal"] = (
    (data["SMA_10"] < data["SMA_30"]) &
    (data["SMA_10"].shift(1) >= data["SMA_30"].shift(1))
)



# STEP 4: APPLY TRADING RULES


# Target position:
# 1 = holding the stock
# 0 = not holding the stock

data["Target Position"] = np.nan

# Buy signal means we want to hold the stock
data.loc[data["Buy Signal"], "Target Position"] = 1

# Sell signal means we want to exit the stock
data.loc[data["Sell Signal"], "Target Position"] = 0

# Carry the previous position forward
data["Target Position"] = data["Target Position"].ffill().fillna(0)


# IMPORTANT:
# Signals are generated using today's closing price.
# Therefore, we apply the position from the NEXT trading day.
# This avoids look-ahead bias.

data["Position"] = data["Target Position"].shift(1).fillna(0)



# STEP 5: CALCULATE DAILY STOCK RETURNS


data["Stock Return"] = data["Close"].pct_change()



# STEP 6: CALCULATE STRATEGY RETURNS


# If Position = 1, we earn the stock return.
# If Position = 0, we earn zero.

data["Strategy Return"] = (
    data["Position"] * data["Stock Return"]
)



# STEP 7: CALCULATE TOTAL RETURN


total_return = (
    (1 + data["Strategy Return"]).prod() - 1
)



# STEP 8: COUNT NUMBER OF TRADES


# Each Buy Signal represents the beginning of a trade.

number_of_trades = int(data["Buy Signal"].sum())



# STEP 9: CALCULATE ANNUALISED SHARPE RATIO


daily_mean = data["Strategy Return"].mean()
daily_std = data["Strategy Return"].std()

if daily_std != 0:
    sharpe_ratio = (
        (daily_mean / daily_std) * np.sqrt(252)
    )
else:
    sharpe_ratio = 0



# STEP 10: CALCULATE MAXIMUM DRAWDOWN


# Grow an investment of ₹1 according to the strategy

data["Cumulative Return"] = (
    1 + data["Strategy Return"]
).cumprod()

# Highest value reached so far

data["Running Maximum"] = (
    data["Cumulative Return"].cummax()
)

# Drawdown from the previous peak

data["Drawdown"] = (
    data["Cumulative Return"] /
    data["Running Maximum"] - 1
)

# Maximum Drawdown

maximum_drawdown = data["Drawdown"].min()



# STEP 11: DISPLAY RESULTS


print("\n========================================")
print("        BACKTEST RESULTS")
print("========================================")

print(f"Total Return        : {total_return:.2%}")
print(f"Number of Trades    : {number_of_trades}")
print(f"Annualised Sharpe   : {sharpe_ratio:.2f}")
print(f"Maximum Drawdown    : {maximum_drawdown:.2%}")



# STEP 12: DISPLAY SIGNALS AND CALCULATIONS


print("\nLast 10 rows of the backtest:")

print(
    data[
        [
            "Close",
            "SMA_10",
            "SMA_30",
            "Buy Signal",
            "Sell Signal",
            "Position",
            "Strategy Return"
        ]
    ].tail(10)
)