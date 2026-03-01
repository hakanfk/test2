import os
import pickle
import asyncio
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt

from pprint import pprint
from decimal import Decimal
from datetime import datetime 

from quantpylib.throttler.aiosonic import HTTPClient 
from quantpylib.wrappers.binance import Binance

def save_pickle(path, obj):
    with open(path, 'wb') as f:
        pickle.dump(obj, f)

def load_pickle(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

start = datetime(2018, 9, 5)
end = datetime.now()

tickers = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT']

async def main():
    bin = Binance()
    await bin.init_client()

    ohlcvs = await asyncio.gather(*[
        bin.get_trade_bars(
            ticker=ticker, 
            start=start, 
            end=end, 
            granularity='d', 
            granularity_multiplier=1
        ) for ticker in tickers
    ])
    save_pickle('ohlcvs.pickle', ohlcvs)
    ohlcvs = load_pickle('ohlcvs.pickle')
    dfs = {ticker:df for ticker,df in zip(tickers,ohlcvs)}

    from strategies import Bollinger, MAverage
    bollinger = Bollinger(
        insts=tickers,
        dfs=dfs,
        start=start,
        end=end,
        portfolio_vol=0.30,
        execrates=0.0,
    )
    bollinger_df = bollinger.run_simulation()
    maverage = MAverage(
        insts=tickers,
        dfs=dfs,
        start=start,
        end=end,
        portfolio_vol=0.30,
        execrates=0.0,
    )
    maverage_df = maverage.run_simulation()

    plt.figure(figsize=(10, 6))
    plt.plot(bollinger_df.index, bollinger_df['cum_ret'], label='bollinger')
    plt.plot(maverage_df.index, maverage_df['cum_ret'], label='maverage')
    
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.title('Cumulative Return Over Time')
    plt.legend()
    plt.grid()
    plt.show()

    await bin.cleanup()

    
if __name__ == "__main__":
    asyncio.run(main())
