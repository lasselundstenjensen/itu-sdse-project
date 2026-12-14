from dataclasses import dataclass
from pathlib import Path

S3_ENDPOINT = "https://itudsip.hel1.your-objectstorage.com"
S3_BUCKET = "data"

PROJECT_ROOT=Path(__file__).resolve().parents[3]

@dataclass(frozen=True)
class TrainingConfig:
    min_date: str = "2024-01-01"
    max_date: str = "2024-01-31"
    num_epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 0.0003
    threshold: float = 0.5
    early_stop_patience: int = 2
    scheduler_patience: int = 3
    random_state: int = 42

@dataclass(frozen=True)
class ImageConfig:
    image_size: tuple[int, int] = (64, 64)
    original_image_size: tuple[int, int] = (1600, 768)
    num_classes: int = 2
    transform_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    transform_std: tuple[float, float, float] = (0.229, 0.224, 0.225)

@dataclass(frozen=True)
class ProjectPaths:
    root: Path = Path(".")
    artifact_dir: Path = Path("artifacts")
    mlflow_state_dir: Path = Path("mlflow-state")
    image_data_dir: Path = Path("data/images/raw")
    metadata_path: Path = Path("data/images/metadata.csv")
    test_data_dir: Path = Path("data/test")

    @property
    def model_path(self) -> Path:
        return self.artifact_dir / "vial_cnn_model.pth"

    @property
    def model_results_path(self) -> Path:
        return self.artifact_dir / "model_results.json"

    @property
    def drift_baseline_stats_path(self) -> Path:
        return self.artifact_dir / "drift_baseline_stats.json"

@dataclass(frozen=True)
class MLflowConfig:
    experiment_name: str = "vial_image_classification"
    model_name: str = "cnn_model"
    state_dir: Path = Path("mlflow-state")

    @property
    def tracking_uri(self) -> str:
        return f"sqlite:///{self.state_dir / 'mlflow-clean.db'}"

    @property
    def artifact_location(self) -> str:
        return str(self.state_dir / "artifacts")
