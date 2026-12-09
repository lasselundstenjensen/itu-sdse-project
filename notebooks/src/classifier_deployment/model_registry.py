from mlflow.tracking import MlflowClient
import mlflow
   
def get_production_model(model_name: str):
    """Fetch the current production model, by alias or by stage.

    Returns (model_uri, version, run_id) or (None, None, None) if there is
    no model in production yet.
    """
    client = MlflowClient()
    # First, try to get the model with the alias "Production"
    try:
        model = client.get_model_version_by_alias(name=model_name, alias="Production")
        if model:
            return f"models:/{model_name}@Production", model.version, model.run_id
    except Exception:
        pass

    # Fall back to checking stage="Production"
    for model in client.search_model_versions(f"name='{model_name}'"):
        if dict(model).get('current_stage') == 'Production':
            return f"models:/{model_name}/{model.version}", model.version, model.run_id

    return None, None, None

def get_production_score(prod_run_id: str):

    prod_run = mlflow.get_run(
        prod_run_id
    )

    return (
        prod_run.data.metrics.get(
            "test_f1_score"
        )
        or
        prod_run.data.metrics.get(
            "f1_score"
        )
    )

def compare_models(best_run,prod_run_id,prod_model_score: float | None):
    train_model_score = best_run.get("metrics.test_f1_score")
    if prod_model_score is None:
        return {
            "promote": True,
            "winner_run_id": best_run["run_id"],
        }

    if train_model_score > prod_model_score:
        return {
            "promote": True,
            "winner_run_id": best_run["run_id"],
            "candidate_score": train_model_score,
            "production_score": prod_model_score,
        }
    else:
        return {
        "promote": False,
        "winner_run_id": prod_run_id,
        "candidate_score": train_model_score,
        "production_score": prod_model_score,
    }