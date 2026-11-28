from pathlib import Path
import pandas as pd
from explore_phase1 import load_labels

labels = load_labels(Path("../ESA-Mission1"))

events = labels.drop_duplicates(subset=["ID"])

events["Year"] = events["StartTime"].dt.year

table = pd.DataFrame(
    {
        "Category" : events["Category"],
        "Year" : events["Year"]
    }
)

table = pd.crosstab(table["Year"], table["Category"]);
print(table)