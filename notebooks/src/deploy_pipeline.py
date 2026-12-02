from classifier_deployment.config02 import (
    Experiment_Config,
    Deployment_Paths,
)

from classifier_deployment.mlflow_setup import setup_mlflow_tracking

from classifier_deployment.model_selection import get_best_run

from classifier_deployment.model_registry import (
    get_production_model, get_production_score, compare_models)
from mlflow import mlflow
from mlflow.tracking import MlflowClient

def deploy_pipeline():

    exp = Experiment_Config()
    paths = Deployment_Paths()

    setup_mlflow_tracking(
        paths.tracking_uri,
        paths.artifact_location,
        exp.experiment_name,
    )

    best_run = get_best_run(
        exp.experiment_name
    )

    model_uri, version, prod_run_id = (
        get_production_model(
            exp.model_name
        )
    )

    if prod_run_id is not None:
        prod_score = get_production_score(
            prod_run_id
        )
    else:
        prod_score = None

    comparison = compare_models(
        best_run,
        prod_score,
    )

    return comparison

print(deploy_pipeline())