from dataclasses import dataclass
from pathlib import Path

PROD_ENDPOINT = "https://mlops-itu-jtk.ondigitalocean.app"
# Where the exported servable model goes (this is what gets baked into the Docker image)
EXPORT_DIR = "models/model"
model_path = EXPORT_DIR
PROJECT_ROOT=Path(__file__).resolve().parents[3]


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
    root: Path = PROJECT_ROOT
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    mlflow_state_dir: Path = PROJECT_ROOT / "mlflow-state"
    export_dir: Path = (PROJECT_ROOT / "models/model")

    @property
    def drift_baseline_stats_path(self)-> Path:
        return self.artifact_dir / "drift_baseline_stats.json"

    @property
    def inference_log_path(self)-> Path:
        return self.artifact_dir / "inference_log.json"

    @property
    def model_results_path(self)-> Path:
        return self.artifact_dir / "model_results.json"

    @property
    def tracking_uri(self)->str:
        return f"sqlite:///{self.mlflow_state_dir / 'mlflow-clean.db'}"
    
    @property
    def artifact_location(self)-> str:
        return str(self.mlflow_state_dir/'artifacts')
    
@dataclass(frozen=True)
class Serving_Ports:
    port: int = 5001
    upstream_port: int = 5002
    upstream_host: str = "127.0.0.1"