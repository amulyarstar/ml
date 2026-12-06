
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import precision_score, recall_score, f1_score

# 1. Load Dataset
columns = [
    "age", "workclass", "fnlwgt", "education",
    "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain",
    "capital_loss", "hours_per_week", "native_country",
    "income"
]

data = pd.read_csv(
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
    names=columns,
    na_values="?",
    skipinitialspace=True
)

# 2. Remove Missing Values
data = data.dropna()

# 3. Encode Target Column
le = LabelEncoder()
data["income"] = le.fit_transform(data["income"])

# 4. Convert Categorical Columns
data = pd.get_dummies(data)

# 5. Separate Input and Output
X = data.drop("income", axis=1)
y = data["income"]

# 6. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Gaussian Naive Bayes
gaussian = GaussianNB()
gaussian.fit(X_train, y_train)

y_pred1 = gaussian.predict(X_test)

print("\nGAUSSIAN NAIVE BAYES")
print("Accuracy:", accuracy_score(y_test, y_pred1))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred1))
print("Precision:", precision_score(y_test, y_pred1, zero_division=0))
print("Recall:", recall_score(y_test, y_pred1, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred1, zero_division=0))

# 8. Multinomial Naive Bayes
multinomial = MultinomialNB()
multinomial.fit(X_train, y_train)

y_pred2 = multinomial.predict(X_test)

print("\nMULTINOMIAL NAIVE BAYES")
print("Accuracy:", accuracy_score(y_test, y_pred2))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred2))
print("Precision:", precision_score(y_test, y_pred2, zero_division=0))
print("Recall:", recall_score(y_test, y_pred2, zero_division=0))
print("F1 Score:", f1_score(y_test, y_pred2, zero_division=0))

# 9. Compare Accuracy
print("\nMODEL COMPARISON")
print("Gaussian Accuracy:", accuracy_score(y_test, y_pred1))
print("Multinomial Accuracy:", accuracy_score(y_test, y_pred2))

# 10. Predict New Sample
sample = X_test.iloc[[0]]

print("\nNEW SAMPLE PREDICTION")
print("Gaussian Prediction:", le.inverse_transform(gaussian.predict(sample)))
print("Multinomial Prediction:", le.inverse_transform(multinomial.predict(sample)))

# 11. Bayesian Network

# Prior probabilities
P_Education = 0.6
P_Occupation = 0.5

# Conditional probabilities
P_Higher_Income = [0.7, 0.5, 0.3, 0.1]
P_Lower_Income = [0.3, 0.5, 0.7, 0.9]

print("\nBAYESIAN NETWORK")
print("Education and Occupation influence Income")

# 12. Probabilistic Inference

# Evidence: Higher Education and Skilled Occupation
P_Higher = 0.6 * 0.5 * 0.7
P_Lower = 0.6 * 0.5 * 0.3

total = P_Higher + P_Lower

print("\nPROBABILISTIC INFERENCE")
print("Probability of Income Above 50K:", P_Higher / total)
print("Probability of Income Below 50K:", P_Lower / total)
