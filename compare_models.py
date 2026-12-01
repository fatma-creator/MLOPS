import sys

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from model_pipeline import prepare_data

path = sys.argv[1]
target = sys.argv[2] if len(sys.argv) > 2 else "income"
X_train, X_test, y_train, y_test = prepare_data(path, target)

models = {
    "random_forest": RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
}

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        mlflow.log_param("model_type", type(model).__name__)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro", f1)
        print(f"{name} : accuracy={acc:.4f} | f1_macro={f1:.4f}")
