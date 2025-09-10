import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest,chi2
from sklearn.metrics import accuracy_score, classification_report

# Loading the dataset
iris = pd.read_csv("/Users/harshsrivastava/Downloads/IRIS.csv")
X = iris.iloc[:, 0:4]
y = iris["species"]

# Splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,                 # Dataset (X = features, y = labels)
    test_size=0.1,        # 20% of data is for testing, 80% for training
    random_state=42       # Seed value for reproducibility (same split every run)
)

# Checking the best feature for classification
select_k_best = SelectKBest(score_func=chi2, k=1)
X_train_k_best = select_k_best.fit_transform(X_train,y_train)
print("Selected features (Univariate Selection):",
      X_train.columns[select_k_best.get_support()])

# Grouping by species
M = iris.loc[iris["species"]=='Iris-setosa',["sepal_length", "sepal_width", "petal_length", "petal_width"]]
N = iris.loc[iris["species"]=='Iris-versicolor',["sepal_length", "sepal_width", "petal_length", "petal_width"]]
O = iris.loc[iris["species"]=='Iris-virginica',["sepal_length", "sepal_width", "petal_length", "petal_width"]]

# Scatter distribution across each category
plt.title("Sepal_length", fontdict={'size' : 20})
plt.scatter(M['sepal_length'], M['sepal_width'], color='blue')
plt.scatter(N['sepal_length'], N['sepal_width'], color='maroon')
plt.scatter(O['sepal_length'],  O['sepal_width'],color='pink')
plt.show()

# Scatter distribution across each category
plt.title("petal_width", fontdict={'size' : 20})
plt.scatter(M['petal_length'], M['petal_width'], color='blue')
plt.scatter(N['petal_length'], N['petal_width'], color='maroon')
plt.scatter(O['petal_length'],  O['petal_width'],color='pink')
plt.show()

# ============================
# Random Forest
# ============================
from sklearn.ensemble import RandomForestClassifier
forest = RandomForestClassifier(
    n_estimators=10,    # Number of trees in the forest
    criterion='gini',    # Function to measure split quality
    max_depth=None,      # Max depth of each tree
    max_features='sqrt', # Number of features to consider at each split
    bootstrap=True,      # Whether bootstrap samples are used
    random_state=42
)
forest.fit(X_train, y_train)


# ============================
# Evaluation Example (LogReg)
# ============================
y_pred = forest.predict(X_test)
print("forest Regression Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))