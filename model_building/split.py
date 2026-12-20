from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from model_building.validate import validate

INPUTS = ['Age', 'CityTier', 'Occupation', 'NumberOfPersonVisiting', 'PreferredPropertyStar', 'MaritalStatus', 'NumberOfTrips', 'Passport', 'OwnCar', 'NumberOfChildrenVisiting', 'Designation', 'MonthlyIncome']
RESPONSE = "ProdTaken"
TEXT_FEATURES = ['Occupation', 'MaritalStatus', 'Designation']

def write_split():
    registered = validate()
    registered = registered.drop_duplicates().replace({"Gender": {"Fe Male": "Female"}})
    for label in TEXT_FEATURES:
        registered[label] = registered[label].str.strip()
    fit_ids, test_ids = train_test_split(
        registered.index, test_size=0.2, random_state=42, stratify=registered[RESPONSE]
    )
    assert not set(fit_ids).intersection(test_ids)
    Path("splits").mkdir(exist_ok=True)
    for subset, row_ids in [("fit", fit_ids), ("test", test_ids)]:
        clean = registered.loc[row_ids, INPUTS + [RESPONSE]]
        clean.to_csv("splits/" + subset + ".csv", index=False)
        counts = clean[RESPONSE].value_counts()
        print(f"{subset}: {len(clean)} records | non-buyers {counts[0]} | buyers {counts[1]}")
    print("Number of scoring fields:", len(INPUTS))

if __name__ == "__main__":
    write_split()
