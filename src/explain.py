import numpy as np

class Tree:
    def __init__(self, name, left=None, right=None, threshold=0.5):
        self.name = name
        self.left = left    # taken when value <= threshold
        self.right = right  # taken when value > threshold
        self.threshold = threshold
        self.leaf = False

class leaf(Tree):
    def __init__(self, value):
        self. value = value
        self.leaf = True


def predict(tree : Tree, instance : dict):
    """
    Return the class predicted by the tree for this instance
    """
    if tree.leaf:
        return tree.value
    elif instance[tree.name] <= tree.threshold:
        return predict(tree.left, instance)
    else:
        return predict(tree.right, instance)

def reachable_classes(tree, features, instance):
    """
    Return the classes reachable for instance with fixed features
    """
    if tree.leaf:
        return {tree.value}
    elif tree.name in features:
        if instance[tree.name] <= tree.threshold:
            return reachable_classes(tree.left, features, instance)
        else:
            return reachable_classes(tree.right, features, instance)
    else:
        return reachable_classes(tree.left, features, instance) | reachable_classes(tree.right, features, instance)

def is_sufficient(tree, features, instance):
    """
    Return True if fixing these features leaves only one reachable class.
    """
    return len(reachable_classes(tree, features, instance)) == 1

def greedy(tree, order, instance):
    """
    Return a subset minimal sufficient explanation
    """
    kept = order
    removed = 0
    for i in range(len(order)):
        candidate = kept.copy()
        candidate.pop(i - removed)
        if is_sufficient(tree, candidate, instance):
            kept = candidate.copy()
            removed = removed + 1
    return kept


def from_sklearn(clf, names):
    """ 
    Return an object Tree representing an sklearn decision Tree 
    """
    t = clf.tree_
    nodes = []
    for i in range(len(t.feature)):
        if t.feature[i] != -2:
            nodes.append(Tree(names[t.feature[i]], threshold=t.threshold[i]))
        else:
            nodes.append(leaf(t.value[i].argmax()))
    for i in range(len(nodes)):
        if  t.children_left[i] == t.children_right[i] == -1:
            pass
        else:
            nodes[i].left = nodes[t.children_left[i]]
            nodes[i].right = nodes[t.children_right[i]]
    return nodes[0] #root

def get_all_instances(X, names):
    """ 
    Return a list with one {feature name: value} dictionary per row of X 
    """
    instances = []
    for i in range(len(X)):
        instances.append(dict(zip(names, X[i])))
    return instances


def top_shap(scores, names, k):
    """
    Return the names of the k features with the largest absolute SHAP score
    """
    scores = np.argsort(np.abs(scores), descending=True)
    top_k = [names[i] for i in scores[:k]]
    return top_k

def is_sufficient_all(trees, features, instance):
    """
    Return True if these features are sufficient on every tree
    """
    for tree in trees:
        if not(is_sufficient(tree, features, instance)):
            return False
    return True

def repair(trees, features, order, instance):
    """
    Return features plus the added variables needed to be sufficient on every tree
    """
    kept = order
    removed = 0
    for i in range(len(order)):
        candidate = kept.copy()
        if candidate[i - removed] not in features:
            candidate.pop(i - removed)
            if is_sufficient_all(trees, candidate, instance):
                kept = candidate.copy()
                removed = removed + 1
    return kept