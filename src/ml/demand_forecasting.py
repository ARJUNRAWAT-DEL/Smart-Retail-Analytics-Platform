"""
Demand Forecasting ML Model for Smart Retail Analytics Platform
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import warnings
import joblib
import pathlib
warnings.filterwarnings('ignore')

try:
    from ..utils.database import get_database_manager
    from ..utils.logger import get_logger
except ImportError:
    # Fallback imports for when running from dashboard
    import sys
    from pathlib import Path
    sys.path.append(str(Path(__file__).parent.parent))
    from utils.database import get_database_manager
    from utils.logger import get_logger

logger = get_logger(__name__)


class DemandForecaster:
    """Demand forecasting using multiple ML algorithms"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize demand forecasting model
        
        Args:
            config: Model configuration
        """
        self.config = config or {
            'forecast_horizon': 30,
            'models': ['simple_forecast'],
            'confidence_interval': 0.95
        }
        
        try:
            self.db_manager = get_database_manager()
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            self.db_manager = None
        
        # Model parameters
        self.forecast_horizon = self.config.get('forecast_horizon', 30)
        self.models = self.config.get('models', ['simple_forecast'])
        self.confidence_interval = self.config.get('confidence_interval', 0.95)
        
        # Trained models storage
        self.trained_models = {}
        
        # Model metadata
        self.model_version = "v1.0.0"
        self.training_date = None
        self.is_trained = False
        
        # Model persistence
        self.model_path = pathlib.Path("models") / "demand_forecast.pkl"
        
        # Attempt autoload
        try:
            if self.model_path.exists():
                if self.load_model(str(self.model_path)):
                    logger.info("Loaded persisted demand forecasting model")
        except Exception as e:
            logger.warning(f"Demand model autoload failed: {e}")
        
        logger.info(f"Demand forecaster initialized with models: {self.models}")
    
    def load_sales_data(self, product_id: Optional[str] = None) -> pd.DataFrame:
        """Load historical sales data for forecasting"""
        
        if not self.db_manager:
            raise ValueError("Database connection required for loading data")
        
        try:
            # Build query
            base_query = """
            SELECT 
                s.product_id,
                s.transaction_date as ds,
                SUM(s.quantity) as y,
                SUM(s.total_amount) as revenue,
                COUNT(s.line_item_id) as transaction_count
            FROM retail_analytics.sales_transactions s
            WHERE s.transaction_date >= CURRENT_DATE - INTERVAL '365 days'
            """
            
            params = {}
            
            if product_id:
                base_query += " AND s.product_id = %(product_id)s"
                params['product_id'] = product_id
            
            base_query += """
            GROUP BY s.product_id, s.transaction_date
            ORDER BY s.product_id, s.transaction_date
            """
            
            df = self.db_manager.execute_query(base_query, params)
            
            if df.empty:
                raise ValueError("No sales data found for the specified criteria")
            
            # Ensure datetime format
            df['ds'] = pd.to_datetime(df['ds'])
            
            logger.info(f"Loaded sales data: {len(df)} records for {df['product_id'].nunique()} products")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load sales data: {e}")
            raise
    
    def prepare_time_series_data(self, df: pd.DataFrame, product_id: str) -> pd.DataFrame:
        """Prepare time series data for a specific product"""
        
        # Filter for specific product
        product_data = df[df['product_id'] == product_id].copy()
        
        if product_data.empty:
            raise ValueError(f"No data found for product {product_id}")
        
        # Create complete date range
        date_range = pd.date_range(
            start=product_data['ds'].min(),
            end=product_data['ds'].max(),
            freq='D'
        )
        
        # Reindex to fill missing dates
        product_data = product_data.set_index('ds').reindex(date_range, fill_value=0)
        product_data.index.name = 'ds'
        product_data = product_data.reset_index()
        
        # Forward fill product information
        product_data['product_id'] = product_id
        
        logger.info(f"Prepared time series data for {product_id}: {len(product_data)} days")
        return product_data
    
    def train_simple_forecast_model(self, ts_data: pd.DataFrame, product_id: str) -> Dict[str, Any]:
        """Train a simple forecasting model using moving averages and trends"""
        
        try:
            # Calculate moving averages
            ts_data['ma_7'] = ts_data['y'].rolling(window=7, min_periods=1).mean()
            ts_data['ma_30'] = ts_data['y'].rolling(window=30, min_periods=1).mean()
            
            # Calculate trend
            recent_data = ts_data.tail(30)
            if len(recent_data) >= 7:
                trend = (recent_data['y'].tail(7).mean() - recent_data['y'].head(7).mean()) / 7
            else:
                trend = 0
            
            # Store model parameters
            model_params = {
                'recent_average': ts_data['y'].tail(30).mean(),
                'trend': trend,
                'seasonality': ts_data['y'].std(),
                'last_values': ts_data['y'].tail(7).tolist()
            }
            
            self.trained_models[product_id] = {
                'simple_forecast': model_params
            }
            
            logger.info(f"Trained simple forecast model for {product_id}")
            
            return {
                'success': True,
                'model_type': 'simple_forecast',
                'parameters': model_params
            }
            
        except Exception as e:
            logger.error(f"Failed to train simple forecast model: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def generate_simple_forecast(self, model_params: Dict[str, Any], horizon: int) -> pd.DataFrame:
        """Generate forecast using simple model"""
        
        # Get model parameters
        base_demand = model_params['recent_average']
        trend = model_params['trend']
        seasonality = model_params['seasonality']
        
        # Generate future dates
        future_dates = pd.date_range(start=datetime.now().date(), periods=horizon, freq='D')
        
        # Generate forecast
        forecasts = []
        for i in range(horizon):
            # Base forecast with trend
            forecast = base_demand + (trend * i)
            
            # Add some seasonal variation
            seasonal_factor = np.sin(2 * np.pi * i / 7) * (seasonality * 0.1)  # Weekly seasonality
            forecast += seasonal_factor
            
            # Add some randomness but keep it realistic
            noise = np.random.normal(0, seasonality * 0.05)
            forecast += noise
            
            # Ensure non-negative
            forecast = max(0, forecast)
            
            forecasts.append(forecast)
        
        # Create forecast dataframe
        forecast_df = pd.DataFrame({
            'ds': future_dates,
            'forecast': forecasts,
            'lower_bound': [max(0, f - seasonality * 0.2) for f in forecasts],
            'upper_bound': [f + seasonality * 0.2 for f in forecasts]
        })
        
        return forecast_df
    
    def train_models(self, product_id: str) -> Dict[str, Any]:
        """Train forecasting models for a specific product"""
        
        try:
            # Load and prepare data
            sales_data = self.load_sales_data(product_id)
            ts_data = self.prepare_time_series_data(sales_data, product_id)
            
            # Initialize results
            results = {
                'product_id': product_id,
                'training_samples': len(ts_data),
                'date_range': (ts_data['ds'].min(), ts_data['ds'].max()),
                'models_trained': [],
                'training_errors': {},
                'success': False
            }
            
            # Train simple forecast model
            model_result = self.train_simple_forecast_model(ts_data, product_id)
            
            if model_result['success']:
                results['models_trained'].append('simple_forecast')
                results['success'] = True
                
                # Mark as trained
                self.is_trained = True
                self.training_date = datetime.now()
                
                # Persist model state (all trained_models dict)
                try:
                    self.save_model(str(self.model_path))
                except Exception as e:
                    logger.warning(f"Could not persist demand forecast model: {e}")
            else:
                results['training_errors']['simple_forecast'] = model_result.get('error', 'Unknown error')
            
            logger.info(f"Model training completed for {product_id}: {len(results['models_trained'])} models trained")
            return results
            
        except Exception as e:
            logger.error(f"Model training failed for {product_id}: {e}")
            return {
                'success': False,
                'error': str(e),
                'models_trained': []
            }
    
    def forecast_product_demand(self, product_id: str, horizon: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """Generate demand forecast for a specific product"""
        
        if product_id not in self.trained_models:
            # Try to train the model first
            train_result = self.train_models(product_id)
            if not train_result['success']:
                raise ValueError(f"No trained models found for product {product_id} and training failed")
        
        horizon = horizon or self.forecast_horizon
        
        forecasts = {}
        
        # Generate forecasts from each trained model
        for model_type, model_params in self.trained_models[product_id].items():
            try:
                if model_type == 'simple_forecast':
                    forecast_df = self.generate_simple_forecast(model_params, horizon)
                    forecasts[model_type] = forecast_df
                    
                logger.info(f"Generated {model_type} forecast for {product_id}")
                
            except Exception as e:
                logger.error(f"Failed to generate {model_type} forecast for {product_id}: {e}")
        
        return forecasts
    
    def forecast_next_30_days(self, product_id: str) -> Dict[str, Any]:
        """Convenience method to forecast next 30 days for a product"""
        
        try:
            # Generate forecasts
            forecasts = self.forecast_product_demand(product_id, 30)
            
            if not forecasts:
                raise ValueError("No forecasts generated")
            
            # For now, just return the simple forecast as ensemble
            forecast_df = list(forecasts.values())[0]
            
            return {
                'product_id': product_id,
                'forecast_horizon': 30,
                'individual_forecasts': forecasts,
                'ensemble_forecast': forecast_df,
                'models_used': list(forecasts.keys()),
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Forecast generation failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'product_id': product_id
            }
    
    def save_model(self, filepath: str) -> bool:
        """Persist demand forecasting state."""
        try:
            filepath = pathlib.Path(filepath)
            filepath.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "trained_models": self.trained_models,
                "model_version": self.model_version,
                "training_date": self.training_date,
                "config": self.config
            }
            joblib.dump(payload, filepath)
            logger.info(f"Demand forecast model saved to {filepath}")
            return True
        except Exception as e:
            logger.error(f"Save model failed: {e}")
            return False

    def load_model(self, filepath: str) -> bool:
        """Load persisted forecasting state."""
        try:
            payload = joblib.load(filepath)
            self.trained_models = payload.get("trained_models", {})
            self.model_version = payload.get("model_version", self.model_version)
            self.training_date = payload.get("training_date")
            self.is_trained = len(self.trained_models) > 0
            return self.is_trained
        except Exception as e:
            logger.error(f"Load model failed: {e}")
            return False


if __name__ == "__main__":
    # Test demand forecasting
    try:
        forecaster = DemandForecaster()
        
        # This would need a real product ID from your database
        sample_product_id = "PROD_000001"
        
        results = forecaster.forecast_next_30_days(sample_product_id)
        
        if results['success']:
            print("✅ Demand Forecasting completed successfully!")
            print(f"📦 Product: {results['product_id']}")
            print(f"📅 Forecast horizon: {results['forecast_horizon']} days")
            print(f"🤖 Models used: {results['models_used']}")
        else:
            print(f"❌ Demand Forecasting failed: {results['error']}")
            
    except Exception as e:
        print(f"❌ Demand forecasting failed: {e}")
