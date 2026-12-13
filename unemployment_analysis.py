import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

# ------------------ CONFIG ------------------
DATA_PATH = "C:/Users/asus/unemployment-analysis/data/unemployment in India.csv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# ------------------ 1. LOAD ------------------
df = pd.read_csv(DATA_PATH)
print(df.head())
print(df.info())

# ------------------ 2. CLEAN ------------------
df.columns = df.columns.str.strip()

# Rename columns to simpler names
rename_map = {
    "Estimated Unemployment Rate (%)": "Unemployment_Rate",
    "Estimated Employed": "Employed",
    "Estimated Labour Participation Rate (%)": "Labour_Participation",
    "Region": "State",
}
df.rename(columns=rename_map, inplace=True)

df["Date"] = pd.to_datetime(df["Date"].str.strip(), dayfirst=True)
df.drop_duplicates(inplace=True)
print("\nMissing values:\n", df.isnull().sum())
df.dropna(subset=["Unemployment_Rate"], inplace=True)

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Month_Name"] = df["Date"].dt.month_name()

# Covid period flag (lockdown in India began late March 2020)
df["Period"] = np.where(df["Date"] >= "2020-03-01", "Covid (2020)", "Pre-Covid")

print("\nSummary statistics:\n", df["Unemployment_Rate"].describe())

# ------------------ 3. OVERALL TREND ------------------
monthly = df.groupby("Date")["Unemployment_Rate"].mean()

plt.figure(figsize=(12, 5))
plt.plot(monthly.index, monthly.values, marker="o", color="tab:blue")
plt.axvline(pd.Timestamp("2020-03-25"), color="red", linestyle="--", label="Lockdown start")
plt.title("Average Unemployment Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Unemployment Rate (%)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_overall_trend.png", dpi=150)
plt.show()

# ------------------ 4. COVID-19 IMPACT ------------------
covid_compare = df.groupby("Period")["Unemployment_Rate"].mean()
print("\nAverage unemployment: Pre-Covid vs Covid\n", covid_compare)

plt.figure(figsize=(6, 5))
sns.barplot(x=covid_compare.index, y=covid_compare.values, palette="Set2")
plt.title("Average Unemployment Rate: Pre-Covid vs Covid")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_covid_comparison.png", dpi=150)
plt.show()

# State-wise impact (change in average rate)
state_period = df.pivot_table(index="State", columns="Period",
                              values="Unemployment_Rate", aggfunc="mean")
state_period["Increase"] = state_period["Covid (2020)"] - state_period["Pre-Covid"]
state_period = state_period.sort_values("Increase", ascending=False)
print("\nTop 10 states by increase:\n", state_period.head(10))

plt.figure(figsize=(10, 7))
state_period["Increase"].head(15).sort_values().plot(kind="barh", color="crimson")
plt.title("Top 15 States by Rise in Unemployment (Covid vs Pre-Covid)")
plt.xlabel("Increase in Unemployment Rate (percentage points)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_state_impact.png", dpi=150)
plt.show()

# Peak month
peak = monthly.idxmax()
print(f"\nPeak unemployment: {monthly.max():.2f}% in {peak.strftime('%B %Y')}")

# ------------------ 5. SEASONAL PATTERNS ------------------
pre = df[df["Period"] == "Pre-Covid"]
month_avg = pre.groupby("Month")["Unemployment_Rate"].mean()

plt.figure(figsize=(10, 5))
sns.barplot(x=month_avg.index, y=month_avg.values, palette="viridis")
plt.title("Average Unemployment by Month (Pre-Covid, excludes pandemic effect)")
plt.xlabel("Month")
plt.ylabel("Unemployment Rate (%)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/04_seasonality_by_month.png", dpi=150)
plt.show()

# Heatmap: State x Month
heat = pre.pivot_table(index="State", columns="Month",
                       values="Unemployment_Rate", aggfunc="mean")
plt.figure(figsize=(12, 9))
sns.heatmap(heat, cmap="YlOrRd", annot=False)
plt.title("Unemployment Rate Heatmap: State vs Month (Pre-Covid)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/05_state_month_heatmap.png", dpi=150)
plt.show()

# Time-series decomposition (needs enough months; skipped if data too short)
if len(monthly) >= 24:
    result = seasonal_decompose(monthly, model="additive", period=12)
    result.plot()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/06_decomposition.png", dpi=150)
    plt.show()
else:
    print("\nNot enough months for seasonal decomposition (needs >= 24).")

# ------------------ 6. AREA (URBAN vs RURAL) ------------------
if "Area" in df.columns:
    area_trend = df.groupby(["Date", "Area"])["Unemployment_Rate"].mean().unstack()
    area_trend.plot(figsize=(12, 5), marker="o")
    plt.title("Urban vs Rural Unemployment")
    plt.ylabel("Unemployment Rate (%)")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/07_urban_rural.png", dpi=150)
    plt.show()

# ------------------ 7. CORRELATION ------------------
num_cols = [c for c in ["Unemployment_Rate", "Employed", "Labour_Participation"] if c in df.columns]
plt.figure(figsize=(6, 5))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/08_correlation.png", dpi=150)
plt.show()

# ------------------ 8. KEY INSIGHTS ------------------
pre_avg = covid_compare.get("Pre-Covid", np.nan)
covid_avg = covid_compare.get("Covid (2020)", np.nan)
print("\n========== KEY INSIGHTS ==========")
print(f"1. Average unemployment rose from {pre_avg:.2f}% (pre-Covid) to {covid_avg:.2f}% (Covid).")
print(f"2. Peak national average: {monthly.max():.2f}% in {peak.strftime('%B %Y')}.")
print(f"3. Most affected state: {state_period.index[0]} (+{state_period['Increase'].iloc[0]:.2f} points).")
print("4. Check the monthly chart and heatmap for seasonal highs/lows.")