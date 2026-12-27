class Tree:
    def __init__(self, name, left=None, right=None, threshold=0.5):
        self.name = name
        self.left = left # represent branch 0
        self.right = right # represent branch 1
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
