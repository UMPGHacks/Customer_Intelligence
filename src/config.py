from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"

SEGMENTATION_ARTIFACT_PATH = (
    MODELS_DIR / "segmentation_artifact.joblib"
)

RETENTION_MODEL_PATH = (
    MODELS_DIR / "retention_model.joblib"
)

RETENTION_INTELLIGENCE_PATH = (
    DATA_DIR / "retention_intelligence.csv"
)
