from src.experiment import *
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

data = fetch_openml(data_id=1120, as_frame=True)
X = data.data
y = data.target
y = y.map({"g": 0, "h": 1}).astype(int)

names = list(X.columns)
X = X.to_numpy()
y = y.to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X ,y, test_size=0.3, stratify=y, random_state=0)

check_all(X_train, y_train, X_test, names, 11, 30, 50)