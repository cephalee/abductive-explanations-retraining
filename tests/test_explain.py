from src.explain import *
from sklearn.tree import DecisionTreeClassifier

x4 = Tree("x4", leaf(0), leaf(1))
x3 = Tree("x3", leaf(0), leaf(1))
x2 = Tree("x2", x4, x3)
x1 = Tree("x1", x3, x2)

a = {"x1": 1, "x2": 1, "x3": 1, "x4": 1}
b = {"x1": 0, "x2": 1, "x3": 0, "x4": 1}
c = {"x1": 1, "x2": 0, "x3": 1, "x4": 0}
d = {"x1": 1, "x2": 0, "x3": 0, "x4": 1}

X = [[0, 0], [0, 1], [1, 0], [1, 1]]
y = [0, 0, 0, 1]
clf = DecisionTreeClassifier(random_state=0).fit(X, y)

names = ["a", "b", "c", "d"]

new_tree = Tree("x3", leaf(0), x4)
order = ["x1", "x2", "x3", "x4"]


def test_predict():
    assert predict(x1, a) == 1
    assert predict(x1, b) == 0
    assert predict(x1, c) == 0
    assert predict(x1, d) == 1
    
def test_is_sufficient():
    assert is_sufficient(x1, ["x2", "x3"], a) == True
    assert is_sufficient(x1, ["x3", "x4"], a) == True
    assert is_sufficient(x1, ["x1"], a) == False
    assert is_sufficient(x1, ["x1", "x3"], a) == False

def test_greedy():
    assert sorted(greedy(x1, ["x4", "x1", "x2", "x3"], a)) == ["x2", "x3"]
    assert sorted(greedy(x1, ["x2", "x1", "x3", "x4"], a)) == ["x3", "x4"]
    assert sorted(greedy(x1, ["x1", "x2", "x3", "x4"], b)) == ["x2", "x3"]
    assert sorted(greedy(x1, ["x2", "x1", "x3", "x4"], b)) == ["x1", "x3"]
    assert sorted(greedy(x1, ["x3", "x1", "x2", "x4"], c)) == ["x1", "x2", "x4"]

def test_from_sklearn():
    tree = from_sklearn(clf, ["x1", "x2"])
    
    assert predict(tree, {"x1": 0, "x2": 1}) == 0
    assert predict(tree, {"x1": 1, "x2": 0}) == 0
    assert predict(tree, {"x1": 1, "x2": 1}) == 1
    assert is_sufficient(tree, ["x2"], {"x1": 0, "x2": 0})
    assert sorted(greedy(tree, ["x1", "x2"], {"x1": 1, "x2": 1})) == ["x1", "x2"]
    
def test_top_shap():
    assert top_shap([0.1, 0.2, 0.3, 0.4], names, 2) == ["d", "c"]
    assert top_shap([0.1, -0.5, 0.3, 0.0], names, 2) == ["b", "c"]
    assert top_shap([-0.1, -0.2, -0.4, -0.3], names, 3) == ["c", "d", "b"]
    assert top_shap([0.0, -0.2, 0.0, 0.0], names, 1) == ["b"]
    assert top_shap([0.4, -0.3, 0.2, -0.1], names, 4) == ["a", "b", "c", "d"]

def test_is_sufficient_all():
    assert is_sufficient_all([x1, new_tree], ["x3", "x4"], a) == True
    assert is_sufficient_all([x1, new_tree], ["x2", "x3"], a) == False

def test_repair():
    assert sorted(repair([x1, new_tree], ["x2", "x3"], order, a)) == ["x2", "x3", "x4"]
    assert sorted(repair([x1, new_tree], ["x3", "x4"], order, a)) == ["x3", "x4"]

if __name__ == "__main__":
    test_predict()
    test_is_sufficient()
    test_greedy()
    test_from_sklearn()
    test_top_shap()
    test_is_sufficient_all()
    test_repair()
    print("All test successfully passed")
