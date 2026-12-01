#Compare and Promote Best Model

import time
import mlflow
from mlflow.tracking import MlflowClient
from ..config.constants import mlflow_tracking_uri, model_name, artifact_path
from .model_selection import main as select_best_run
from .production_model import main as get_production

mlflow.set_tracking_uri(mlflow_tracking_uri)
client = MlflowClient()


def wait_for_deployment(model_name, version, stage='Staging', max_attempts=20):
    status = False
    for attempt in range(max_attempts):
        model_version_details = dict(client.get_model_version(name=model_name, version=version))
        if model_version_details['current_stage'] == stage:
            print(f'Transition completed to {stage}')
            status = True
            break
        else:
            print(f"Waiting for transition to {stage} (current: {model_version_details['current_stage']})")
            time.sleep(2)
    return status


def main():
    experiment_best = select_best_run()
    production_model_uri, prod_model_version, prod_model_run_id = get_production()

    # Compare prod and best trained model
    train_model_score = experiment_best.get("metrics.test_f1_score")
    if train_model_score is None:
        train_model_score = experiment_best.get("metrics.f1_score")

    model_status = {}
    run_id = None

    if production_model_uri is not None:
        prod_run = mlflow.get_run(prod_model_run_id)
        prod_model_score = prod_run.data.metrics.get("test_f1_score") or prod_run.data.metrics.get("f1_score")

        model_status["current"] = train_model_score
        model_status["prod"] = prod_model_score

        print("Comparing models:")
        print(f"  Current best (training): {train_model_score}")
        print(f"  Production: {prod_model_score}")

        if train_model_score > prod_model_score:
            print("New model is better. Promoting the new model.")
            run_id = experiment_best["run_id"]
        else:
            print("Current production model is better. Keeping it.")
    else:
        print("No model in production. The trained model will be promoted.")
        run_id = experiment_best["run_id"]

    print(f"Selected run: {run_id}")

    # Promote best model
    # Find the registered version that belongs to the winning run
    versions = [mv for mv in client.search_model_versions(f"name='{model_name}'") if mv.run_id == run_id]
    if not versions:
        print("Run was not registered yet, registering it now")
        model_details = mlflow.register_model(f"runs:/{run_id}/{artifact_path}", name=model_name)
        version = model_details.version
    else:
        version = versions[0].version

    print(f"Promoting {model_name} version {version}")

    # Always via Staging
    model_version_details = dict(client.get_model_version(name=model_name, version=version))
    if model_version_details['current_stage'] != 'Staging':
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Staging",
            archive_existing_versions=True,
        )
        wait_for_deployment(model_name, version, 'Staging')

    # And to Production (we only get here if the comparison above decided we should)
    if run_id is not None:
        client.transition_model_version_stage(
            name=model_name,
            version=version,
            stage="Production",
            archive_existing_versions=True,
        )
        wait_for_deployment(model_name, version, 'Production')
        client.set_registered_model_alias(name=model_name, alias="Production", version=str(version))
        client.set_model_version_tag(model_name, version, "deployed_to", "production")
        print(f"{model_name} version {version} is now in Production")

    return run_id, version


if __name__ == "__main__":
    main()