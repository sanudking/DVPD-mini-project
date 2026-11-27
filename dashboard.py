import textwrap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

df = pd.read_csv("data.csv", encoding="ISO-8859-1", parse_dates=["InvoiceDate"])
print("Source: UCI Online Retail | rows, cols:", df.shape)
print(df.dtypes, "\n")
print("Missing values:\n", df.isna().sum(), "\n")

df = df.dropna(subset=["Description"])
df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
service = ["POST", "DOT", "M", "BANK CHARGES", "PADS", "AMAZONFEE", "CRUK", "D", "S", "B", "C2"]
df = df[~df["StockCode"].astype(str).isin(service)]
df["Revenue"] = df["Quantity"] * df["UnitPrice"]

q1, q3 = df["Revenue"].quantile([0.25, 0.75])
fence = q3 + 1.5 * (q3 - q1)
n_out = int((df["Revenue"] > fence).sum())
print(f"Outlier fence: {fence:.2f}, lines above: {n_out}")
df["RevenueCapped"] = df["Revenue"].clip(upper=fence)

top_c = df["Country"].value_counts().head(5).index
df["CountryGrp"] = np.where(df["Country"].isin(top_c), df["Country"], "Other")

df["logQty"], df["logPrice"] = np.log1p(df["Quantity"]), np.log1p(df["UnitPrice"])

df["Month"] = df["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
df["Hour"] = df["InvoiceDate"].dt.hour

GREY, HI = "#BDBDBD", "#1F5FA8"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 9, "axes.titlelocation": "left"})
k = FuncFormatter(lambda v, _: f"£{v/1000:,.0f}K")

fig, axs = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
try:
    fig.canvas.manager.window.resize(1300, 720)
except Exception:
    pass
fig.suptitle("Online Retail (Dec 2010 - Dec 2011): where does revenue come from?",
             fontsize=12, fontweight="bold", x=0.01, ha="left")

def title(ax, text):
    ax.set_title(textwrap.fill(text, 48))

ax = axs[0, 0]
m = df.groupby("Month")["Revenue"].sum()
m = m[m.index < "2011-12-01"]
ax.plot(m.index, m.values, color=HI, marker="o")
ax.scatter([m.idxmax()], [m.max()], color=HI, s=90, zorder=3)
ax.set_ylim(0); ax.yaxis.set_major_formatter(k)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
ax.set_xticks(m.index[::2]); ax.tick_params(axis="x", rotation=45)
title(ax, f"Revenue peaks in {m.idxmax():%b %Y} (£{m.max()/1e6:.1f}M), ahead of the holidays")

ax = axs[0, 1]
p = df.groupby("Description")["Revenue"].sum().nlargest(10).sort_values()
ax.barh([n.title()[:26] for n in p.index], p.values, color=[HI if i == len(p) - 1 else GREY for i in range(len(p))])
ax.xaxis.set_major_formatter(k)
title(ax, f"Top product: {p.index[-1].title()[:26]} (£{p.iloc[-1]/1000:.0f}K)")

ax = axs[0, 2]
c = df.groupby("CountryGrp")["Revenue"].sum().sort_values()
c = c / c.sum() * 100
ax.barh(c.index, c.values, color=[HI if i == len(c) - 1 else GREY for i in range(len(c))])
for y, v in enumerate(c.values):
    ax.text(v + 1, y, f"{v:.1f}%", va="center", fontsize=8)
ax.set_xlim(0, c.max() * 1.15); ax.set_xlabel("% of revenue")
title(ax, f"{c.index[-1]} brings {c.iloc[-1]:.0f}% of revenue: the business is concentrated")

ax = axs[1, 0]
h = df.groupby("Hour")["InvoiceNo"].nunique()
ax.bar(h.index, h.values, color=[HI if v == h.max() else GREY for v in h.values])
ax.set_xlabel("Hour of day"); ax.set_ylabel("Orders")
title(ax, f"Ordering peaks at {h.idxmax()}:00; plan promotions and support around it")

ax = axs[1, 1]
hb = ax.hexbin(df["logPrice"], df["logQty"], gridsize=40, cmap="Blues", mincnt=1, bins="log")
fig.colorbar(hb, ax=ax, label="lines (log count)", shrink=0.8)
r = df["logPrice"].corr(df["logQty"])
ax.set_xlabel("log(1 + unit price)"); ax.set_ylabel("log(1 + quantity)")
title(ax, f"Pricier items sell in smaller quantities (r = {r:.2f}); association, not proof of cause")

ax = axs[1, 2]
ax.hist(np.log10(df["Revenue"]), bins=50, color=GREY)
ax.axvline(np.log10(fence), color=HI, linewidth=2)
ax.text(np.log10(fence) + 0.05, ax.get_ylim()[1] * 0.9, f"cap £{fence:.1f}", color=HI, fontsize=8)
ax.set_xlabel("Line revenue, log10(£)"); ax.set_ylabel("Order lines")
title(ax, f"{n_out:,} lines ({n_out/len(df):.0%}) exceed the cap and were capped, not deleted")

fig.text(0.01, 0.005, "Source: UCI Machine Learning Repository, Online Retail (Chen, 2015). "
         "Cleaned: cancellations, invalid prices, service codes removed.", fontsize=7, color="#555555")
plt.savefig("dashboard.png", dpi=200)
plt.show()