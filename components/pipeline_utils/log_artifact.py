from .local_tracking import Artifact


def log_artifact(artifact_name, artifact_type, artifact_description, filename, run):
    """
    Store the provided filename as a versioned local artifact for later pipeline steps.

    :param artifact_name: name for the artifact
    :param artifact_type: type for the artifact (just a string like "raw_data", "clean_data" and so on)
    :param artifact_description: a brief description of the artifact
    :param filename: local filename for the artifact
    :param run: current local pipeline run
    :return: None
    """
    artifact = Artifact(
        artifact_name,
        type=artifact_type,
        description=artifact_description,
    )
    artifact.add_file(filename)
    run.log_artifact(artifact)
