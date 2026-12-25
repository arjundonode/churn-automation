import sys
from datetime import datetime

from src import config, data

batch = data.load_raw().query("Churn == 'No'").sample(1000).drop(columns="Churn")
if "--drift" in sys.argv:
    batch["MonthlyCharges"] *= 1.4

config.INCOMING_DIR.mkdir(parents=True, exist_ok=True)
path = config.INCOMING_DIR / f"batch_{datetime.now():%Y%m%d_%H%M%S}.csv"
batch.to_csv(path, index=False)
print("Created", path)
