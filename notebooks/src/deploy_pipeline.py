from mlflow import mlflow
from mlflow.tracking import MlflowClient
import json

from classifier_deployment.config02 import (
    Experiment_Config,
    Deployment_Paths,
)

from classifier_deployment.mlflow_setup import setup_mlflow_tracking

from classifier_deployment.model_selection import get_best_run

from classifier_deployment.model_registry import (get_production_model, get_production_score, compare_models)

from classifier_deployment.model_promotion import (wait_for_deployment, find_or_register_model, stage_model,promote_model)

from classifier_deployment.model_export import (resolve_model_uri,export_model,create_version_info)

from classifier_deployment.drift import (run_drift_detection,load_inference_logs,load_baseline_stats)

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

    model_uri, description = resolve_model_uri(
    exp.model_name,
    exp.experiment_name,
    exp.artifact_path,
)

    export_model(
        model_uri,
        paths.export_dir,
    )

    version_info = create_version_info(
        exp.model_name,
        paths.export_dir,
    )

    results = run_drift_detection(paths.inference_log_path, paths.drift_baseline_stats_path, exp.drift_default_days,exp.drift_ks_pvalue_threshold,)

    return {
    "best_run_id": best_run["run_id"],
    "production_run_id": prod_run_id,
    "comparison": comparison,
    "version_info": version_info,
    "drift": results,
}

print(deploy_pipeline())
print(
    json.dumps(
        deploy_pipeline(),
        indent=2,
        default=str,
    )
)
