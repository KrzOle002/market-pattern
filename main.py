import pandas as pd
import numpy as np
from dataclasses import dataclass
import matplotlib.pyplot as plt

@dataclass(frozen=True)
class Ekstremum:
    dzien: int
    cena: float
    dzien_potwierdzenia: int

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



# print(newest_data[["Zamkniecie","Zwrot","Log_zwrot"]].head())
# print(newest_data["Log_zwrot"].sum())
# print (np.log(end_price / start_price))

def search_point(price, sigma):
    peak = True
    peak_price = []
    low_price = []
    candidate_price = price[0]
    candidate_date = 0

    
    for i in range(len(price)):
        if(peak):
            if(price[i] > candidate_price):
                candidate_price = price[i]
                candidate_date = i
            elif(price[i]< candidate_price * (1-sigma)):
                peak_price.append(Ekstremum(candidate_date,candidate_price,i))
                peak = False
                candidate_price = price[i]
                candidate_date = i
        else: 
            if(price[i] < candidate_price):
                candidate_price = price[i]
                candidate_date = i
            elif(price[i] > candidate_price * (1+sigma)):
                low_price.append(Ekstremum(candidate_date,candidate_price,i))
                peak = True
                candidate_price = price[i]
                candidate_date = i

    return peak_price, low_price


prices = wig_data.loc["2001":, "Zamkniecie"].to_numpy()
dates = wig_data.loc["2001":].index
peak_price, low_price = search_point(prices,0.05)

print(len(peak_price))
print(len(low_price))

for e in peak_price[:5]:
    print(f"{dates[e.dzien].date()} cena szytu {e.cena} i potwierdzono {dates[e.dzien_potwierdzenia].date()}")

time_line = peak_price + low_price

sorted_time_line = sorted(time_line, key=lambda e: e.dzien)

ekstremum_price = pd.Series([e.cena for e in sorted_time_line])

ekstremum_height = ekstremum_price.diff().abs()
ekstremum_ratio = ekstremum_height / ekstremum_height.shift(1)

print(ekstremum_ratio.describe())

ekstremum_ratio.hist(bins=100)
plt.axvline(0.618, color="red")
plt.axvline(1.618, color="red")
plt.show()

np.log(ekstremum_ratio).hist(bins=50)
plt.axvline(np.log(0.618), color="red")
plt.axvline(np.log(1.618), color="red")
plt.show()