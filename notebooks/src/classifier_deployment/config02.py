from dataclasses import dataclass
from pathlib import Path

PROD_ENDPOINT = "https://mlops-itu-jtk.ondigitalocean.app"
# Where the exported servable model goes (this is what gets baked into the Docker image)
EXPORT_DIR = "models/model"
model_path = EXPORT_DIR

@dataclass(frozen=True)
class Experiment_Config:
    model_name: str = "cnn_model"
    experiment_name: str = "vial_image_classification"
    artifact_path: str = "model_pyfunc"
    model_version: int = 1 
    drift_default_days: int = 7
    drift_ks_pvalue_threshold: float = 0.05
    
@dataclass(frozen=True)
class Deployment_Paths:
    root: Path = Path('.')
    artifact_dir: Path = Path("artifacts")
    mlflow_state_dir: Path = Path("mlflow-state")
    drift_baseline_stats_path: Path = Path("artifacts/drift_baseline_stats.json")
    inference_log_path: Path = Path("artifacts/inference_log.json")
    model_results_path: Path= Path("artifacts/model_results.json")

    @property
    def tracking_uri(self)->str:
        return f"sqlite:///{self.mlflow_state_dir / 'mlflow.db'}"

    @property
    def artifact_location(self)-> str:
        return str(self.mlflow_state_dir/'artifacts')
    
@dataclass(frozen=True)
class Serving_Ports:
    port: int = 5001
    upstream_port: int = 5002
    upstream_host: str = "127.0.0.1"