import pandas as pd
import numpy as np

wig_raw_data = pd.read_csv("./data/wig20_d.csv")
wig_raw_data["Data"] = pd.to_datetime(wig_raw_data["Data"])
wig_data = wig_raw_data.set_index("Data")
mask = wig_data["Otwarcie"] == wig_data["Najnizszy"]
year_mask = mask.groupby(mask.index.year).mean()


wig_data["Zwrot"] = wig_data["Zamkniecie"].pct_change()
wig_data["Log_zwrot"] = np.log(wig_data["Zamkniecie"] / wig_data["Zamkniecie"].shift(1))
newest_data = wig_data.loc["2001":]

end_price = newest_data["Zamkniecie"].iloc[-1]
start_price = wig_data["Zamkniecie"].loc["2000"].iloc[-1]

print(newest_data[["Zamkniecie","Zwrot","Log_zwrot"]].head())
print(newest_data["Log_zwrot"].sum())
print (np.log(end_price / start_price))



