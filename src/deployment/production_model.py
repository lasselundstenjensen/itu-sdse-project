#Get Production Model

import mlflow
from mlflow.tracking import MlflowClient
from ..config.constants import mlflow_tracking_uri, model_name

mlflow.set_tracking_uri(mlflow_tracking_uri)


def get_production_model():
    """Fetch the current production model, by alias or by stage.

    Returns (model_uri, version, run_id) or (None, None, None) if there is
    no model in production yet.
    """
    client = MlflowClient()
    # First, try to get the model with the alias "Production"
    try:
        model = client.get_model_version_by_alias(name=model_name, alias="Production")
        if model:
            print('Production model name: ', model_name)
            print('Production model version:', model.version)
            print('Production model run id:', model.run_id)
            return f"models:/{model_name}@Production", model.version, model.run_id
    except Exception:
        pass

    # Fall back to checking stage="Production"
    for model in client.search_model_versions(f"name='{model_name}'"):
        if dict(model).get('current_stage') == 'Production':
            print('Production model name: ', model_name)
            print('Production model version:', model.version)
            print('Production model run id:', model.run_id)
            return f"models:/{model_name}/{model.version}", model.version, model.run_id

    print('No model in production')
    return None, None, None


def main():
    production_model_uri, prod_model_version, prod_model_run_id = get_production_model()
    return production_model_uri, prod_model_version, prod_model_run_id


if __name__ == "__main__":
    main()