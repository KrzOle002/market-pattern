import pandas as pd

wig_raw_data = pd.read_csv("./data/wig20_d.csv")
wig_raw_data["Data"] = pd.to_datetime(wig_raw_data["Data"])
wig_data = wig_raw_data.set_index("Data")

print(wig_data.head())

print( "{} {}".format(wig_data["Zamkniecie"].max(), wig_data["Zamkniecie"].idxmax()))

print("{} {}".format(wig_data["Zamkniecie"].min(), wig_data["Zamkniecie"].idxmin()))


mask = wig_data["Otwarcie"] == wig_data["Najnizszy"]
year_mask = mask.groupby(mask.index.year).mean()
print(year_mask.loc[2001:])

