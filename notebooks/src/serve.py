import uvicorn

from classifier_deployment.config02 import (
    Experiment_Config,
    Deployment_Paths,
)

from serving_api import (create_app)

from scoring_server import (start_scoring_server)

from classifier_deployment.drift import (run_drift_detection,)

def main():

    exp = Experiment_Config()
    paths = Deployment_Paths()

    scoring_proc = start_scoring_server(
        model_path=str(paths.export_dir),
        host="127.0.0.1",
        port=5001,
    )

    def drift_runner(days):

        return run_drift_detection(
            paths.inference_log_path,
            paths.drift_baseline_stats_path,
            days,
            exp.drift_ks_pvalue_threshold,
        )

    app = create_app(
        model_path=paths.export_dir,
        upstream_host="127.0.0.1",
        upstream_port=5001,
        scoring_proc_getter=lambda: scoring_proc,
        drift_runner=drift_runner,
        drift_default_days=exp.drift_default_days,
    )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
    )
    
if __name__ == "__main__":
    main()