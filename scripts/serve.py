import uvicorn

from src.classifier_deployment.config02 import (
    Experiment_Config,
    Deployment_Paths,
    Serving_Ports,
)

from src.serving_api import (create_app)

from src.scoring_server import (start_scoring_server)

from src.classifier_deployment.monitoring.drift import (run_drift_detection,)

def main():

    exp = Experiment_Config()
    paths = Deployment_Paths()
    ports = Serving_Ports()

    scoring_proc = start_scoring_server(
        model_path=str(paths.export_dir),
        host=ports.upstream_host,
        port=ports.upstream_port,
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
        upstream_host=ports.upstream_host,
        upstream_port=ports.upstream_port,
        scoring_proc_getter=lambda: scoring_proc,
        drift_runner=drift_runner,
        drift_default_days=exp.drift_default_days,
    )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=ports.port,
    )
    
if __name__ == "__main__":
    main()
