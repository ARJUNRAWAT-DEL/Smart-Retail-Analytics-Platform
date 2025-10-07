"""
Machine Learning package for Smart Retail Analytics Platform
Advanced AI/ML models for customer segmentation, demand forecasting, and anomaly detection
"""

from .customer_segmentation import CustomerSegmentation
from .demand_forecasting import DemandForecaster
from .anomaly_detection import AnomalyDetector
from .recommendation_engine import RecommendationEngine
from .churn_prediction import ChurnPredictor

__all__ = [
    'CustomerSegmentation',
    'DemandForecaster',
    'AnomalyDetector',
    'RecommendationEngine',
    'ChurnPredictor'
]

__version__ = '1.0.0'
