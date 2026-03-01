import numpy as np 
import pandas as pd 

from pprint import pprint

from quantpylib.simulator.alpha import Alpha

class Bollinger(Alpha):
    
    def compute_forecasts(self,date,eligibles):
        forecasts = {}
        for inst in eligibles:
            forecasts[inst] = self.dfs[inst].at[date,'alpha']
        return forecasts

    def pre_compute(self,date_range):
        for inst in self.insts:
            inst_df = self.dfs[inst]
            bollinger = (inst_df['close'] - inst_df['close'].rolling(14).mean()) / inst_df['close'].rolling(14).std()
            self.dfs[inst]['alpha'] = bollinger
            
    def post_compute(self,date_range):
        for inst in self.insts:
            self.dfs[inst]['alpha'] = self.dfs[inst]['alpha'].ffill()
            self.dfs[inst]['eligible'] = self.dfs[inst]['eligible'] & \
                (~pd.isna(self.dfs[inst]['alpha']))

class MAverage(Alpha):

    def compute_forecasts(self,date,eligibles):
        forecasts = {}
        for inst in eligibles:
            forecasts[inst] = self.dfs[inst].at[date,'alpha']
        return forecasts

    def pre_compute(self,date_range):
        for inst in self.insts:
            inst_df = self.dfs[inst]
            trending_0 = np.where(inst_df.close.rolling(10).mean() > inst_df.close.rolling(20).mean(),1,-1)
            trending_1 = np.where(inst_df.close.rolling(15).mean() > inst_df.close.rolling(30).mean(),1,-1)
            trending_2 = np.where(inst_df.close.rolling(20).mean() > inst_df.close.rolling(50).mean(),1,-1)
            trending = trending_0 + trending_1 + trending_2
            trending = trending.astype(np.float64)
            trending[0:50] = np.nan
            self.dfs[inst]['alpha'] = trending

    def post_compute(self,date_range):
        for inst in self.insts:
            self.dfs[inst]['alpha'] = self.dfs[inst]['alpha'].ffill()
            self.dfs[inst]['eligible'] = self.dfs[inst]['eligible'] & \
                (~pd.isna(self.dfs[inst]['alpha']))

