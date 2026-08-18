# Junho Lee (utg2ue)
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. LOAD SAVED RESULTS
# --------------------------------------------------

multi_day = pd.read_csv("multi_day_results.csv")
multi_window = pd.read_csv("multi_window_results.csv")


# --------------------------------------------------
# 2. CHART 1:
# SAME-SECOND R-SQUARED ACROSS DAYS
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    multi_day["day"],
    multi_day["same_r2"],
)

plt.title("Same-Second OFI Price Impact Across Trading Days")
plt.xlabel("Trading Day")
plt.ylabel("R-Squared")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig(
    "same_second_r2_by_day.png",
    dpi=300,
)

plt.show()


# --------------------------------------------------
# 3. CHART 2:
# SAME-SECOND R-SQUARED ACROSS TIME WINDOWS
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.bar(
    multi_window["window"],
    multi_window["same_r2"],
)

plt.title("Same-Second OFI Price Impact Across Intraday Windows")
plt.xlabel("Market Window")
plt.ylabel("R-Squared")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig(
    "same_second_r2_by_window.png",
    dpi=300,
)

plt.show()


# --------------------------------------------------
# 4. CHART 3:
# FORWARD PREDICTIVE R-SQUARED
# --------------------------------------------------

forward_average = pd.DataFrame(
    {
        "Horizon": ["1 Second", "2 Seconds", "5 Seconds"],
        "Average_R2": [
            multi_day["1s_r2"].mean(),
            multi_day["2s_r2"].mean(),
            multi_day["5s_r2"].mean(),
        ],
    }
)

plt.figure(figsize=(10, 6))

plt.bar(
    forward_average["Horizon"],
    forward_average["Average_R2"],
)

plt.title("Average Forward Predictive Power of OFI")
plt.xlabel("Forward Horizon")
plt.ylabel("Average R-Squared")

plt.tight_layout()
plt.savefig(
    "forward_predictive_r2.png",
    dpi=300,
)

plt.show()


# --------------------------------------------------
# 5. PRINT SUMMARY
# --------------------------------------------------

print("\nAverage same-second R-squared across days:")
print(multi_day["same_r2"].mean())

print("\nAverage forward R-squared:")
print(forward_average.to_string(index=False))

print("\nCharts saved:")
print("same_second_r2_by_day.png")
print("same_second_r2_by_window.png")
print("forward_predictive_r2.png")