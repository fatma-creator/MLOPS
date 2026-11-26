"""Fonctions modulaires du pipeline ML."""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report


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
    """Entraîne un RandomForest et retourne le modèle."""
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Affiche et retourne les performances du modèle."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1 macro : {f1:.4f}")
    print(classification_report(y_test, y_pred))
    return acc, f1


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé."""
    return joblib.load(path)
