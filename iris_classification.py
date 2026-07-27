# ==========================================
# Iris Flower Classification
# ==========================================

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# Load Dataset
# ==========================================

iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

print("First Five Rows")
print(X.head())

print("\nTarget Names")
print(iris.target_names)

print("\nDataset Shape")
print(X.shape)

# ==========================================
# EDA
# ==========================================

print("\nMissing Values")
print(X.isnull().sum())

sns.pairplot(pd.concat([X, pd.DataFrame(y, columns=["Species"])], axis=1), hue="Species")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(X.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ==========================================
# Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================================
# Models
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "KNN": KNeighborsClassifier(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    print("\n==============================")
    print(name)
    print("==============================")

    print("Accuracy :", acc)

    print(confusion_matrix(y_test, pred))

    print(classification_report(y_test, pred))

    results.append([name, acc])

# ==========================================
# Compare Models
# ==========================================

results = pd.DataFrame(results, columns=["Model", "Accuracy"])

print(results)

sns.barplot(x="Model", y="Accuracy", data=results)
plt.ylim(0.8,1.0)
plt.title("Model Comparison")
plt.show()

# ==========================================
# Prediction
# ==========================================

best_model = RandomForestClassifier(random_state=42)

best_model.fit(X_train, y_train)

sample = [[5.1,3.5,1.4,0.2]]

prediction = best_model.predict(sample)

print("\nPredicted Flower :", iris.target_names[prediction][0])
