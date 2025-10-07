"""
Quick training script for both models (segmentation + demand forecasting).
Usage:
  python scripts/train_models.py
"""
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root / "src"))

from ml.customer_segmentation import CustomerSegmentation
from ml.demand_forecasting import DemandForecaster
from utils.database import get_database_manager

def train_segmentation():
    print("== Customer Segmentation ==")
    model = CustomerSegmentation()
    res = model.fit_predict()
    if res.get("success"):
        print(f"Trained. Customers: {res['n_customers_segmented']}")
        model.save_model(str(project_root / "models" / "customer_segmentation.pkl"))
    else:
        print("Failed:", res.get("error"))

def train_forecast():
    print("== Demand Forecasting ==")
    db = get_database_manager()
    df = db.execute_query("SELECT product_id FROM retail_analytics.products LIMIT 1")
    if df.empty:
        print("No products found; abort forecast training.")
        return
    pid = df.iloc[0,0]
    model = DemandForecaster()
    res = model.train_models(pid)
    if res.get("success"):
        model.save_model(str(project_root / "models" / "demand_forecast.pkl"))
        print(f"Trained demand model for {pid}")
    else:
        print("Failed:", res.get("error"))

if __name__ == "__main__":
    train_segmentation()
    train_forecast()
    print("Done.")
