"""All settings in one place, so you never hunt through code to change them."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "raw" / "churn.csv"
INCOMING_DIR = ROOT / "data" / "incoming"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
MODEL_FILE = MODEL_DIR / "champion.joblib"

DATA_URL = ("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv")

ID_COL = "customerID"
TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL

MIN_AUC = 0.80          # a model weaker than this is never used
CONTACT_FRACTION = 0.20 # retention team can call the riskiest 20%
DRIFT_LIMIT = 0.20      # PSI above this means the data has changed a lot
