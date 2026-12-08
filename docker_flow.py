"""Étape 06 : tâches Docker + flow CD."""

import subprocess  # nosec B404
from pathlib import Path

from prefect import flow, get_run_logger, task

PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_NAME = "fatma_boussaada_4dsi9_mlops"
DOCKER_USER = "fatmaboussaada3"
CONTAINER_NAME = "api_container"
REMOTE_IMAGE = f"{DOCKER_USER}/{IMAGE_NAME}:latest"


def _docker(cmd, check=True):
    """Exécute une commande docker et retourne sa sortie."""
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
    if check and result.returncode != 0:
        raise RuntimeError(f"Échec ({result.returncode}) : {result.stderr}")
    return result.stdout


@task(name="docker_build", retries=1)
def docker_build():
    _docker(["docker", "build", "-t", IMAGE_NAME, "."])


@task(name="docker_tag")
def docker_tag():
    _docker(["docker", "tag", IMAGE_NAME, REMOTE_IMAGE])


@task(name="docker_push", retries=2, retry_delay_seconds=30)
def docker_push():
    # nécessite d'avoir fait "docker login" avant
    _docker(["docker", "push", REMOTE_IMAGE])


@task(name="docker_run")
def docker_run():
    # supprime l'ancien conteneur s'il existe
    _docker(["docker", "rm", "-f", CONTAINER_NAME], check=False)
    _docker(
        [
            "docker", "run", "-d", "--restart", "unless-stopped",
            "-p", "8000:8000",
            "--name", CONTAINER_NAME,
            IMAGE_NAME,
        ]
    )


@flow(name="cd")
def cd_flow():
    """CD : build, run, tag et push de l'image Docker."""
    docker_build()
    docker_run()
    docker_tag()
    docker_push()


@flow(name="build")
def build_flow():
    """Build, tag et push de l'image Docker."""
    docker_build()
    docker_tag()
    docker_push()


@flow(name="run")
def run_flow():
    """Lancement du conteneur Docker."""
    docker_run()


if __name__ == "__main__":
    cd_flow()
