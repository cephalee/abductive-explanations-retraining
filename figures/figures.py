import pandas as pd
import matplotlib.pyplot as plt
 
df = pd.read_csv("../results/trees.csv")
df["name"] = df["name"].replace("default-of-credit-card-clients", "credit card")
df["start_greedy"] = 1
rates = ["start_greedy", "start_shap", "survival_greedy", "survival_shap"]
df[rates] = df[rates] * 100
 
# figure 1: greedy and SHAP, before and after retraining
sorted_df = df.sort_values("survival_greedy")
colors = ["tab:orange", "tab:blue"]
fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.5), sharey=True)
sorted_df.plot.barh(x="name", y=["start_shap", "start_greedy"], ax=left, color=colors, width=0.7, legend=False)
sorted_df.plot.barh(x="name", y=["survival_shap", "survival_greedy"], ax=right, color=colors, width=0.7)
left.set_title("Starting model")
right.set_title("After retraining")
left.set_ylabel("")
left.set_xlabel("Sufficient sets (%)")
right.set_xlabel("Sufficient sets (%)")
left.set_xlim(0, 105)
right.set_xlim(0, 105)
right.legend(["SHAP", "greedy"], loc="lower right", reverse=True)
plt.tight_layout()
plt.savefig("start_and_after.png", dpi=300)
 
# figure 2: survival against the number of features
plt.figure(figsize=(6, 4))
plt.scatter(df["n_features"], df["survival_greedy"])
for i in range(len(df)):
    offset = (5, 4)
    if df["name"][i] == "kc1":
        offset = (5, -11)
    plt.annotate(df["name"][i], (df["n_features"][i], df["survival_greedy"][i]), xytext=offset, textcoords="offset points")
plt.xlim(9, 26)
plt.ylim(0, 50)
plt.xlabel("Number of features")
plt.ylabel("Survival after retraining (%)")
plt.tight_layout()
plt.savefig("features.png", dpi=300)
 
