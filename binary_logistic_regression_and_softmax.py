# 1. IMPORT LIBRARIES
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
    classification_report
)


# 2. LOAD DATASET
data = pd.read_csv("dataset.csv")

print(data.head())
print(data.info())


# 3. PREPARE DATA
X = data.drop("target", axis=1)
y = data["target"]


# 4. TRAIN-TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42
)


# 5. BINARY LOGISTIC REGRESSION
binary_model = LogisticRegression()

binary_model.fit(X_train, y_train)

y_pred = binary_model.predict(X_test)
y_prob = binary_model.predict_proba(X_test)[:, 1]


# 6. EVALUATION
print("\nBINARY LOGISTIC REGRESSION")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC:",
      roc_auc_score(y_test, y_prob))


# 7. SOFTMAX REGRESSION
softmax_model = LogisticRegression(
    multi_class="multinomial",
    max_iter=1000
)

softmax_model.fit(X_train, y_train)

y_pred_multi = softmax_model.predict(X_test)


# 8. EVALUATION
print("\nSOFTMAX REGRESSION")

print("Accuracy:",
      accuracy_score(y_test, y_pred_multi))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_multi))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_multi))


# 9. COMPARISON
print("\n========== COMPARISON ==========")

print("Binary Logistic Accuracy:",
      accuracy_score(y_test, y_pred))

print("Softmax Accuracy:",
      accuracy_score(y_test, y_pred_multi))
