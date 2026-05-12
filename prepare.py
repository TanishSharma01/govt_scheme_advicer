import pandas as pd

df = pd.read_csv(
    "govt_scheme_beneficiaries_10000.csv"
)

df = df.fillna("Unknown")

df["combined"] = (
    "Age " + df["age"].astype(str) +
    " Income " + df["annual_income_rs"].astype(str) +
    " Occupation " + df["occupation"] +
    " State " + df["state"] +
    " Category " + df["social_category"] +
    " Scheme " + df["scheme_applied"] +
    " Status " + df["application_status"]
)

df.to_csv("processed_schemes.csv", index=False)

print("Processed dataset saved.")