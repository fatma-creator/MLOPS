import argparse
import os
import joblib
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "adult_prepared.csv"
TARGET = "income"
MODEL_PATH = "model.joblib"
PREPARED_PATH = "prepared_data.joblib"


def step_prepare():
    """Étape 1 : prepare_data() puis sauvegarde des jeux train/test."""
    print("=== PREPARE : préparation des données ===")
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH, TARGET)
    joblib.dump((X_train, X_test, y_train, y_test), PREPARED_PATH)
    print(f"Train : {X_train.shape} | Test : {X_test.shape}")
    print(f"Données préparées sauvegardées dans {PREPARED_PATH}")


def get_prepared_data():
    """Recharge les données préparées (ou les prépare si absentes)."""
    if not os.path.exists(PREPARED_PATH):
        print("Données préparées introuvables : lancement de prepare_data()...")
        step_prepare()
    return joblib.load(PREPARED_PATH)


def step_train():
    """Étape 2 : train_model() puis save_model()."""
    print("=== TRAIN : entraînement du modèle ===")
    X_train, X_test, y_train, y_test = get_prepared_data()
    model = train_model(X_train, y_train)
    save_model(model, MODEL_PATH)


def step_load():
    """Étape 3 : load_model() seule."""
    print("=== LOAD : chargement du modèle ===")
    model = load_model(MODEL_PATH)
    print("Modèle chargé :", model)


def step_evaluate():
    """Étape 4 : load_model() puis evaluate_model()."""
    print("=== EVALUATE : évaluation du modèle ===")
    X_train, X_test, y_train, y_test = get_prepared_data()
    model = load_model(MODEL_PATH)
    evaluate_model(model, X_test, y_test)


def run_all():
    """Exécute toutes les étapes dans l'ordre."""
    step_prepare()
    step_train()
    step_load()
    step_evaluate()


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--load", action="store_true", help="Charger le modèle sauvegardé"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    parser.add_argument("--all", action="store_true", help="Exécuter toutes les étapes")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        return

    if args.all:
        run_all()
        return

    if args.prepare:
        step_prepare()
    if args.train:
        step_train()
    if args.load:
        step_load()
    if args.evaluate:
        step_evaluate()


if __name__ == "__main__":
    main()
