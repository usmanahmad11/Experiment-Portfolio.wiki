# Flowers Classification using IRIS Data

Iris flower classification is a very popular machine-learning project. The iris dataset contains three classes of flowers, Versicolor, Setosa, Virginica, and each class contains 4 features, ‘Sepal length’, ‘Sepal width’, ‘Petal length’, ‘Petal width’. The aim of the iris flower classification is to predict flowers based on their specific features.

### Prerequisites:
* Numpy- 1.19.3
* Matplotlib- 3.3.2
* Seaborn – 0.11.1
* Pandas – 1.2.4
* Scikit-learn – 0.24.2

### Steps 
* Load the data
* Analyze and visualize the dataset
* Model training
* Model Evaluation
* Testing the model


#### 1. Load the Data
To load the dataset you need to use an online dataset repository using  Scikit-learn – 0.24.2 library.
* from sklearn import datasets
* dataset = datasets.load_iris()

#### 2. Analyze and visualize the dataset
* Analyze the dataset using matplotlib.pyplot and pandas library. 
* Make plots and graphs of the dataset.

#### 3. Model training
* You can use the Logistic Regression algorithm for the classification of the flowers.
```python
from sklearn.linear_model import LogisticRegression
 model = LogisticRegression()
 model.fit(X_train, y_train)
```

#### 4.  Model Evaluation
`model.score(X_test, y_test)`
* Create a **heatmap **confusion matrix for the model accuracy. 





