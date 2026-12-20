import pandas as pd

KEYS = ['CustomerID', 'ProdTaken', 'Age', 'TypeofContact', 'CityTier', 'DurationOfPitch', 'Occupation', 'Gender', 'NumberOfPersonVisiting', 'NumberOfFollowups', 'ProductPitched', 'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport', 'PitchSatisfactionScore', 'OwnCar', 'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome']

def validate():
    records = pd.read_csv("data/tourism.csv")
    checks = {
        "Required variables": set(KEYS).issubset(records.columns),
        "Known fields only": set(records.columns).issubset(KEYS + ["Unnamed: 0"]),
        "Distinct customer key": records.CustomerID.notna().all() and records.CustomerID.is_unique,
        "Two binary outcomes": set(records.ProdTaken.unique()) == {0, 1},
        "Nonempty": len(records) > 0
    }
    print(pd.Series(checks, name="Passed").to_string())
    if not all(checks.values()):
        raise ValueError("Registration failed")
    print(f"Rows: {records.shape[0]:,} | duplicate rows: {records.duplicated().sum()}")
    print("Missing cells:", records.isnull().sum().sum())
    print(pd.crosstab(index=records.ProdTaken, columns="Frequency").to_string())
    return records

if __name__ == "__main__":
    validate()
