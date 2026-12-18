import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_squared_error, r2_score, confusion_matrix,
    ConfusionMatrixDisplay, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, roc_auc_score)

# ===== Regression =====
d = pd.read_csv("diabetes.csv")
print(d.shape); print(d.head()); print(d.describe())
print("Missing:", d.isnull().sum().sum(), "Duplicates:", d.duplicated().sum())

sns.histplot(d["target"], kde=True); plt.show()
plt.figure(figsize=(9,7)); sns.heatmap(d.corr(), annot=True, fmt=".2f", cmap="coolwarm"); plt.show()
sns.regplot(data=d, x="bmi", y="target", line_kws={"color":"red"}); plt.show()

X, y = d.drop(columns="target"), d["target"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
reg = make_pipeline(StandardScaler(), LinearRegression()).fit(Xtr, ytr)
pred = reg.predict(Xte)

mse = mean_squared_error(yte, pred)
print("MSE:", mse, "RMSE:", np.sqrt(mse))
print("R2 train:", r2_score(ytr, reg.predict(Xtr)), "R2 test:", r2_score(yte, pred))
print("R2 CV:", cross_val_score(reg, Xtr, ytr, cv=5, scoring="r2").mean())

plt.scatter(yte, pred); plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.show()
pd.Series(reg[-1].coef_, index=X.columns).sort_values().plot.barh(title="Coefficients"); plt.show()

# ===== Classification =====
c = pd.read_csv("breast_cancer.csv")
print(c.shape); print(c.head())
print("Missing:", c.isnull().sum().sum(), "Duplicates:", c.duplicated().sum())
print(c["diagnosis"].value_counts())

sns.countplot(data=c, x="diagnosis"); plt.show()
for col in ["mean radius", "mean concavity"]:
    sns.boxplot(data=c, x="diagnosis", y=col); plt.show()
top = c.corr()["diagnosis"].abs().sort_values(ascending=False).head(9).index
plt.figure(figsize=(9,7)); sns.heatmap(c[top].corr(), annot=True, fmt=".2f", cmap="coolwarm"); plt.show()

X, y = c.drop(columns="diagnosis"), c["diagnosis"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(Xtr, ytr)
pred, prob = clf.predict(Xte), clf.predict_proba(Xte)[:, 1]

for n, f in [("Accuracy", accuracy_score), ("Precision", precision_score),
             ("Recall", recall_score), ("F1", f1_score)]:
    print(n, f(yte, pred))
print("AUC", roc_auc_score(yte, prob))
print("F1 CV", cross_val_score(clf, Xtr, ytr, cv=5, scoring="f1").mean())

ConfusionMatrixDisplay(confusion_matrix(yte, pred), display_labels=["Benign","Malignant"]).plot(); plt.show()
fpr, tpr, _ = roc_curve(yte, prob)
plt.plot(fpr, tpr); plt.plot([0,1], [0,1], "k--")
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC"); plt.show()
