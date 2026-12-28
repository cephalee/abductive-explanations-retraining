from src.explain import *
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer

x4 = Tree("x4", leaf(0), leaf(1))
x3 = Tree("x3", leaf(0), leaf(1))
x2 = Tree("x2", x4, x3)
x1 = Tree("x1", x3, x2)

a = {"x1": 1, "x2": 1, "x3": 1, "x4": 1}
b = {"x1": 0, "x2": 1, "x3": 0, "x4": 1}
c = {"x1": 1, "x2": 0, "x3": 1, "x4": 0}
d = {"x1": 1, "x2": 0, "x3": 0, "x4": 1}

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
    data = load_breast_cancer()
    names = data.feature_names
    X = data.data
    y = data.target
    clf = DecisionTreeClassifier(random_state=0, max_depth=2)
    clf.fit(X,y)
    
    tree = from_sklearn(clf, names)
    expected = clf.predict(X) 
    instances = get_all_instances(X, names)
    predicted = []
    
    for i in range(len(instances)):
        predicted.append(predict(tree, instances[i]))

    assert (expected == predicted).all()
    
if __name__ == "__main__":
    test_predict()
    test_is_sufficient()
    test_greedy()
    test_from_sklearn()
    print("All test successfully passed")
