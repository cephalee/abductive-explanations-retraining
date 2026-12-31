from src.explain import *

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.utils import resample
import numpy as np
import shap


def train_on_bootstrap(X, y, depth, seed):
    """
    Return a decision tree trained on a bootstrap sample of X and y
    """
    X,y = resample(X,y, random_state=seed)
    clf = DecisionTreeClassifier(random_state=0, max_depth=depth)
    return clf.fit(X,y)
    
def get_models(X, y, n_models=21): 
    """
    Return n_models trees, each trained on its own bootstrap sample. They share one depth, chosen by cross-validation on the macro F1 score
    """
    search = GridSearchCV(DecisionTreeClassifier(random_state=0), {"max_depth": [3, 5, 7]}, cv=5, scoring="f1_macro")
    search.fit(X, y)
    depth = search.best_params_["max_depth"]

    models = []
    for i in range(n_models):
        models.append(train_on_bootstrap(X, y, depth, i))
    return models

def check(tree, features, instance, start_class):
    """
    Return "holds", "breaks" or "excluded" for this explanation on a retrained tree
    """
    if predict(tree, instance) != start_class:
        return "excluded"
    if is_sufficient(tree, features, instance):
        return "holds"
    return "breaks"

def rates(results):
    """
    Print the mean and standard deviation of the survival rate over the models, then the mean rate of excluded results
    """
    rates_holds = []
    rates_excluded = []

    for i in results:
        n_holds = i.count("holds")
        n_breaks = i.count("breaks")
        n_excluded = i.count("excluded")

        rates_holds.append(n_holds / (n_holds + n_breaks))
        rates_excluded.append(n_excluded / len(i))

    print("survival:", np.mean(rates_holds), "std:", np.std(rates_holds), "excluded:", np.mean(rates_excluded))

def all_agree(trees, instance, start_class):
    """
    Return True if every tree predicts start_class for this instance
    """
    for i in range(len(trees)):
        if predict(trees[i], instance) != start_class:
            return False
    return True
    
def check_all(X_train, y_train, X_test, names, n_models=21, n_orders=30, n_clients=50):
    """
    Test the explanations of the starting model on the retrained models. Return the results of greedy and SHAP, with one list per retrained model
    """
    models = get_models(X_train, y_train, n_models)
    trees = []
    sizes = []
    costs = []
    rng = np.random.default_rng(0)
    
    
    for i in range(len(models)):
        trees.append(from_sklearn(models[i], names))

    values = shap.TreeExplainer(models[0]).shap_values(X_test)
    results_greedy = [[] for _ in range(n_models - 1)]
    results_shap = [[] for _ in range(n_models - 1)]
    instances = get_all_instances(X_test, names)
    choices = rng.choice(len(instances), size=n_clients, replace=False)
    
    for c in choices:
        instance = instances[c]
        start_class = predict(trees[0], instance)
        scores = values[c, :, 0]
        agree = all_agree(trees[1:], instance, start_class)

        for o in range(n_orders):
            order = rng.permutation(names).tolist()
            greedy_features = greedy(trees[0], order, instance)
            shap_features = top_shap(scores, names, len(greedy_features))
            sizes.append(len(greedy_features))
            
            if agree:
                costs.append(len(repair(trees[1:], greedy_features, order, instance)) / len(greedy_features))
            
            for i in range(len(trees)-1):
                results_greedy[i].append(check(trees[i+1], greedy_features, instance, start_class))
                results_shap[i].append(check(trees[i+1], shap_features, instance, start_class))


    get_slopes(results_greedy, sizes, n_orders)
    print("greedy")
    rates(results_greedy)
    print("shap")
    rates(results_shap)
    print("cost:", np.mean(costs), "std:", np.std(costs))
    print("clients kept:", len(costs) / n_orders)
    
    return results_greedy, results_shap

def survival(results, k):
    """
    Return the share of models on which explanation k still holds, without the excluded ones
    """
    columns = np.array(results)[:, k]
    holds = sum(columns == "holds")
    breaks = sum(columns == "breaks")
    return holds / (holds + breaks)
    
def get_slopes(results, sizes, n_orders):
    """
    Return one slope per client: how much survival changes when the explanation has one more feature
    Clients whose explanations all have the same size are left out
    """
    slopes = []
    
    for i in range(0, len(sizes), n_orders):
        x = sizes[i:i+n_orders]
        y = []
        for k in range(i, i + n_orders): 
            y.append(survival(results,k))
            
        
        if len(set(x)) > 1 :
            slope = np.polyfit(x,y,1)[0]
            if not(np.isnan(slope)):
                slopes.append(slope) 
            
    print("h2 slope:", np.mean(slopes), "std:", np.std(slopes))
    print("clients for h2:", len(slopes))
    return slopes