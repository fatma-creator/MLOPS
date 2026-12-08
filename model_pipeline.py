"""Fonctions modulaires du pipeline ML (avec suivi MLflow)."""

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Configuration MLflow
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mlflow.set_experiment("ml_project")

# Identifiant du run courant (partagé entre train / evaluate / save)
_RUN_ID = None


def prepare_data(path, target, test_size=0.2, random_state=42):
    """Charge le CSV, prétraite les données et retourne train/test."""
    df = pd.read_csv(path)
    df = df.dropna()

    X = df.drop(columns=[target])
    y = df[target]

    # Encodage des variables catégorielles
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Normalisation
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """Entraîne un RandomForest, logue hyperparamètres et modèle dans MLflow."""
    global _RUN_ID
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    with mlflow.start_run(run_name="training") as run:
        _RUN_ID = run.info.run_id
        mlflow.log_param("model_type", type(model).__name__)
        for k, v in model.get_params().items():
            mlflow.log_param(k, v)
        mlflow.log_param("n_train_samples", len(X_train))

        model.fit(X_train, y_train)
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
    return model


def evaluate_model(model, X_test, y_test):
    """Affiche et retourne les performances, et les logue dans MLflow."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1 macro : {f1:.4f}")
    print(classification_report(y_test, y_pred))

    with mlflow.start_run(run_id=_RUN_ID):
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro", f1)
    return acc, f1


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle avec joblib et l'enregistre comme artefact."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")

    with mlflow.start_run(run_id=_RUN_ID):
        mlflow.log_artifact(path)


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé."""
    return joblib.load(path)
