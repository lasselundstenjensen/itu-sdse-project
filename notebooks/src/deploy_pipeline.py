from mlflow import mlflow
from mlflow.tracking import MlflowClient

from classifier_deployment.config02 import (
    Experiment_Config,
    Deployment_Paths,
)

from classifier_deployment.mlflow_setup import setup_mlflow_tracking

from classifier_deployment.model_selection import get_best_run

from classifier_deployment.model_registry import (get_production_model, get_production_score, compare_models)

from classifier_deployment.model_promotion import (wait_for_deployment, find_or_register_model, stage_model,promote_model)

def deploy_pipeline():

    exp = Experiment_Config()
    paths = Deployment_Paths()

    setup_mlflow_tracking(
        paths.tracking_uri,
        paths.artifact_location,
        exp.experiment_name,
    )

    print(paths.tracking_uri)
    print(paths.artifact_location)

    best_run = get_best_run(
        exp.experiment_name
    )

    if best_run is None:
        raise ValueError(f'Best run from training not found')
    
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
    best_run,prod_run_id,
    prod_score,
)
    if comparison["promote"] and comparison["winner_run_id"] is None:
        raise ValueError(f'Comparison broke no promote or winner chosen')
    
    if comparison["promote"]:

        run_id = comparison["winner_run_id"]

        from mlflow.tracking import MlflowClient

        artifacts = client.list_artifacts(
            comparison["winner_run_id"]
        )

        for artifact in artifacts:
            print(artifact.path)

        version = find_or_register_model(
            exp.model_name,
            run_id,
            exp.artifact_path,
        )

        stage_model(
            exp.model_name,
            version,
        )

        promote_model(
            exp.model_name,
            version,
        )

    return {
    "best_run_id": best_run["run_id"],
    "production_run_id": prod_run_id,
    "comparison": comparison,
}

print(deploy_pipeline())