"""Pipeline Prefect : automatisation des étapes du projet ML (Atelier 3)."""

import argparse
import shutil
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

import main as ml_main

PROJECT_DIR = Path(__file__).resolve().parent

# On ne scanne que nos fichiers (sinon venv/ ralentit les analyses).
CODE_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]

# Paramètres de l'API FastAPI (Atelier 4)
API_HOST = "0.0.0.0"  # nosec B104
API_PORT = "8000"


def run_command(cmd):
    """Exécute une commande dans le dossier du projet."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(cmd))
    result = subprocess.run(  # nosec B603
        cmd,
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.stdout:
        logger.info(result.stdout)
    if result.stderr:
        logger.warning(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {' '.join(cmd)}")


@task(name="fetch_project")
def fetch_project():
    """Étape 06 : récupère la dernière version du projet depuis git."""
    logger = get_run_logger()
    if not (PROJECT_DIR / ".git").exists():
        logger.warning("Pas de dépôt git ici : récupération ignorée.")
        return False
    try:
        run_command(["git", "pull", "--ff-only"])
    except RuntimeError:
        logger.warning("git pull a échoué : on continue avec la version locale.")
        return False
    return True


@task(name="install_dependencies")
def install_dependencies():
    """Installe les dépendances listées dans requirements.txt."""
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="format_code")
def format_code():
    """Formate le code avec black."""
    run_command([sys.executable, "-m", "black", *CODE_FILES])


@task(name="check_quality")
def check_quality():
    """Vérifie la qualité du code avec flake8."""
    run_command(
        [
            sys.executable,
            "-m",
            "flake8",
            "--max-line-length=88",
            "--extend-ignore=E203,W503",
            *CODE_FILES,
        ]
    )


@task(name="check_security")
def check_security():
    """Analyse la sécurité du code avec bandit."""
    run_command([sys.executable, "-m", "bandit", "-q", *CODE_FILES])


@task(name="run_unit_tests")
def run_unit_tests():
    """Exécute les tests unitaires avec pytest."""
    run_command([sys.executable, "-m", "pytest", "-q", "tests"])


@task(name="clean_artifacts")
def clean_artifacts():
    """Supprime les fichiers générés (modèle, données préparées, caches)."""
    logger = get_run_logger()
    for name in ["prepared_data.joblib", "model.joblib"]:
        path = PROJECT_DIR / name
        if path.exists():
            path.unlink()
            logger.info("Supprimé : %s", name)
    for folder in ["__pycache__", ".pytest_cache"]:
        shutil.rmtree(PROJECT_DIR / folder, ignore_errors=True)


@task(name="prepare_data")
def prepare_data_task():
    """Prépare les données (main.step_prepare)."""
    ml_main.step_prepare()


@task(name="train_model")
def train_model_task():
    """Entraîne le modèle sur les données préparées."""
    X_train, _, y_train, _ = ml_main.get_prepared_data()
    return ml_main.train_model(X_train, y_train)


@task(name="save_model")
def save_model_task(model):
    """Sauvegarde le modèle entraîné."""
    ml_main.save_model(model, ml_main.MODEL_PATH)


@task(name="load_model")
def load_model_task():
    """Charge le modèle sauvegardé."""
    return ml_main.load_model(ml_main.MODEL_PATH)


@task(name="evaluate_model")
def evaluate_model_task(model):
    """Évalue le modèle sur le jeu de test."""
    _, X_test, _, y_test = ml_main.get_prepared_data()
    return ml_main.evaluate_model(model, X_test, y_test)


@task(name="predict")
def predict_task(model, n_samples=5):
    """Prédit les n premiers exemples du jeu de test."""
    logger = get_run_logger()
    _, X_test, _, y_test = ml_main.get_prepared_data()
    predictions = model.predict(X_test[:n_samples]).tolist()
    logger.info("Prédictions : %s", predictions)
    logger.info("Valeurs réelles : %s", list(y_test[:n_samples]))
    return predictions


@task(name="start_api")
def start_api():
    """Étape 04 : lance l'API FastAPI (app.py) avec uvicorn."""
    logger = get_run_logger()
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app:app",
        "--reload",
        "--host",
        API_HOST,
        "--port",
        API_PORT,
    ]
    logger.info("API sur http://127.0.0.1:%s/docs (Ctrl+C pour arrêter)", API_PORT)
    try:
        subprocess.run(cmd, cwd=PROJECT_DIR, check=False)  # nosec B603
    except KeyboardInterrupt:
        logger.info("API arrêtée.")


@flow(name="install")
def install_flow():
    """Installe les dépendances."""
    install_dependencies()


@flow(name="clean")
def clean_flow():
    """Nettoie les fichiers générés."""
    clean_artifacts()


@flow(name="code")
def code_flow():
    """Suivi du code : formatage, qualité, sécurité, tests unitaires."""
    format_code()
    check_quality()
    check_security()
    run_unit_tests()


@flow(name="train")
def train_flow():
    """Prépare les données, entraîne puis sauvegarde le modèle."""
    prepare_data_task()
    model = train_model_task()
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Charge le modèle et l'évalue."""
    model = load_model_task()
    evaluate_model_task(model)


@flow(name="predict")
def predict_flow():
    """Charge le modèle et fait des prédictions."""
    model = load_model_task()
    predict_task(model)


@flow(name="api")
def api_flow():
    """Lance l'API FastAPI qui expose predict()."""
    start_api()


@flow(name="all")
def all_flow():
    """Pipeline complet : dépendances, code, données, modèle, évaluation."""
    fetch_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_unit_tests()
    prepare_data_task()
    model = train_model_task()
    save_model_task(model)
    evaluate_model_task(model)


FLOWS = {
    "all": all_flow,
    "code": code_flow,
    "install": install_flow,
    "clean": clean_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "predict": predict_flow,
    "api": api_flow,
}


def parse_args():
    """Lit l'argument --flow de la ligne de commande."""
    parser = argparse.ArgumentParser(description="Pipeline ML avec Prefect")
    parser.add_argument(
        "--flow",
        choices=sorted(FLOWS),
        default="all",
        help="Flow à exécuter (par défaut : all)",
    )
    return parser.parse_args()


def main():
    """Lance le flow demandé."""
    args = parse_args()
    FLOWS[args.flow]()


if __name__ == "__main__":
    main()
