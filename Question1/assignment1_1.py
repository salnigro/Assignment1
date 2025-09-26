import pandas as pd

# --- Raw data ---
data = {
    "Height_in": [65.8,71.5,69.4,68.2,67.8,68.7,69.8,70.1,67.9,66.8],
    "Weight_lb": [112,136,153,142,144,123,141,136,112,120],
    "Age_yr":    [30,19,45,22,29,50,51,23,17,39],
    "Grip_kg":   [30,31,29,28,24,26,22,20,19,31],
    "Frailty":   ["N","N","N","Y","Y","N","Y","Y","N","N"]
}

# --- Save raw data ---
df_raw = pd.DataFrame(data)
df_raw.to_csv("Question1/raw_frailty_data.csv", index=False)

# --- Read raw data back ---
df = pd.read_csv("raw_frailty_data.csv")
print("Raw Data:")
print(df)
# --- Unit standardization ---
df["Height_m"] = df["Height_in"] * 0.0254
df["Weight_kg"] = df["Weight_lb"] * 0.45359237

# --- Feature engineering ---
df["BMI"] = (df["Weight_kg"] / (df["Height_m"]**2)).round(2)

# AgeGroup feature
def categorize_age(age):
    if age < 30:
        return "<30"
    elif 30 <= age <= 45:
        return "30–45"
    elif 46 <= age <= 60:
        return "46–60"
    else:
        return ">60"

df["AgeGroup"] = df["Age_yr"].apply(categorize_age)

# --- Categorical → numeric encoding ---
# Binary encoding
df["Frailty_binary"] = df["Frailty"].map({"Y":1, "N":0}).astype("int8")

# One-hot encode AgeGroup
df = pd.get_dummies(df, columns=["AgeGroup"], prefix="AgeGroup")
df.to_csv('Question1/reports/Processed_frailty_data.csv', index=False)
print("\nProcessed Data:")
print(df)
# --- EDA summary (numeric cols only) ---
summary = df.describe().loc[["mean","50%","std"]]  # median = 50%
summary.rename(index={"50%":"median"}, inplace=True)

# --- Correlation: Grip strength vs Frailty ---
correlation = df["Grip_kg"].corr(df["Frailty_binary"])

# --- Save findings report ---
report = []
report.append("# Frailty Data Analysis Findings\n")
report.append("## Summary Statistics (numeric columns)\n")
report.append(summary.to_string())
report.append("\n## Correlation\n")
report.append(f"Correlation between Grip_kg and Frailty_binary: **{correlation:.3f}**")

with open("Question1/reports/reports_findings.md","w") as f:
    f.write("\n".join(report))

print("\nSummary Statistics:")
print(summary)
print("\nCorrelation between Grip_kg and Frailty_binary:", correlation)
