#Model Selection

import json
from pprint import pprint
import mlflow
from ..config.constants import experiment_name, mlflow_tracking_uri
from ..config.paths import model_results_path

mlflow.set_tracking_uri(mlflow_tracking_uri)

def main():
    experiment = mlflow.get_experiment_by_name(experiment_name)
    experiment_ids = [experiment.experiment_id]

    # The best run of the experiment is the one with the highest test F1-score
    experiment_best = mlflow.search_runs(
        experiment_ids=experiment_ids,
        order_by=["metrics.test_f1_score DESC"],
        max_results=1,
    ).iloc[0]
    print("Best run:", experiment_best["run_id"])
    print("Test F1-score:", experiment_best.get("metrics.test_f1_score"))

    with open(model_results_path, "r") as f:
        model_results = json.load(f)
    pprint(model_results["classification_report"])
    return experiment_best

if __name__ == "__main__":
    main()