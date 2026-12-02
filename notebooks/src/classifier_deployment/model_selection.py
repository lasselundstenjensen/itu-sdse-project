import mlflow

def get_best_run(experiment_name: str):
    experiment = mlflow.get_experiment_by_name(experiment_name)

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["metrics.test_f1_score DESC"],
        max_results=1,
    )

    if runs.empty:
        raise ValueError(
            f"No runs found for experiment '{experiment_name}'."
        )

    return runs.iloc[0]