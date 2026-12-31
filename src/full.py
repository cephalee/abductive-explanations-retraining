from src.experiment import *
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
import pandas as pd

ids = [1067, 958, 1021, 847, 761, 45026, 1019, 846, 821, 42477]
rows = []
for i in ids:
    data = fetch_openml(data_id=i, as_frame=True)
    X = data.data
    print(data.details["name"], X.shape)
    y = data.target
    y = y.map({y.unique()[0]: 0, y.unique()[1]: 1}).astype(int)
    names = list(X.columns)
    X = X.to_numpy()
    y = y.to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(X ,y, test_size=0.3, stratify=y, random_state=0)

    survival_greedy, survival_shap, start_shap = check_all(X_train, y_train, X_test, names)
    rows.append([data.details["name"], survival_greedy, survival_shap, start_shap, X.shape[1]])

df = pd.DataFrame(rows, columns=["name", "survival_greedy", "survival_shap", "start_shap", "n_features"])
df.to_csv("results/trees.csv", index=False)
