"""
Demand Forecasting ML Model for Smart Retail Analytics Platform
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

# Time series models
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
import joblib

# ML models
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from ..utils.logger import get_logger, LoggerMixin, log_execution, log_ml_metrics
from ..utils.config_loader import get_ml_config
from ..utils.database import get_database_manager

logger = get_logger(__name__)


class DemandForecaster(LoggerMixin):
    """Advanced demand forecasting using multiple ML algorithms"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize demand forecasting model
        
        Args:
            config: Model configuration
        """
        self.config = config or get_ml_config('demand_forecasting')
        self.db_manager = get_database_manager()
        
        # Model parameters
        self.forecast_horizon = self.config.get('forecast_horizon', 30)
        self.models = self.config.get('models', ['prophet', 'arima', 'rf'])
        self.seasonality_mode = self.config.get('seasonality_mode', 'multiplicative')
        self.confidence_interval = self.config.get('confidence_interval', 0.95)
        
        # Trained models storage
        self.trained_models = {}
        self.scalers = {}
        self.feature_columns = []
        
        # Model metadata
        self.model_version = "v1.0.0"
        self.training_date = None
        self.is_trained = False
        
        self.logger.info(f"Demand forecaster initialized with models: {self.models}")
    
    @log_execution
    def load_sales_data(self, product_id: Optional[str] = None, 
                       start_date: Optional[str] = None, 
                       end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Load historical sales data for forecasting
        
        Args:
            product_id: Specific product ID (if None, loads all products)
            start_date: Start date for data
            end_date: End date for data
            
        Returns:
            Sales data DataFrame
        """
        # Default date range: last 2 years
        if not end_date:
            end_date = datetime.now().strftime('%Y-%m-%d')
        if not start_date:
            start_date = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
        
        # Build query
        base_query = """
        SELECT 
            s.product_id,
            s.transaction_date as ds,
            SUM(s.quantity) as y,
            SUM(s.total_amount) as revenue,
            COUNT(s.line_item_id) as transaction_count,
            AVG(s.unit_price) as avg_price,
            p.category,
            p.subcategory,
            p.price as list_price
        FROM retail_analytics.sales_transactions s
        JOIN retail_analytics.products p ON s.product_id = p.product_id
        WHERE s.transaction_date BETWEEN %s AND %s
        """
        
        params = {'start_date': start_date, 'end_date': end_date}
        
        if product_id:
            base_query += " AND s.product_id = %(product_id)s"
            params['product_id'] = product_id
        
        base_query += """
        GROUP BY s.product_id, s.transaction_date, p.category, p.subcategory, p.price
        ORDER BY s.product_id, s.transaction_date
        """
        
        df = self.db_manager.execute_query(base_query, params)
        
        if df.empty:
            raise ValueError("No sales data found for the specified criteria")
        
        # Ensure datetime format
        df['ds'] = pd.to_datetime(df['ds'])
        
        self.logger.info(f"Loaded sales data: {len(df)} records for {df['product_id'].nunique()} products")
        return df
    
    @log_execution
    def prepare_time_series_data(self, df: pd.DataFrame, product_id: str) -> pd.DataFrame:
        """
        Prepare time series data for a specific product
        
        Args:
            df: Sales data DataFrame
            product_id: Product ID to prepare data for
            
        Returns:
            Time series DataFrame for the product
        """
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
        info_columns = ['product_id', 'category', 'subcategory', 'list_price']
        for col in info_columns:
            if col in product_data.columns:
                product_data[col] = product_data[col].fillna(method='ffill').fillna(method='bfill')
        
        # Fill missing product_id
        product_data['product_id'] = product_id
        
        # Add time-based features
        product_data['year'] = product_data['ds'].dt.year
        product_data['month'] = product_data['ds'].dt.month
        product_data['day'] = product_data['ds'].dt.day
        product_data['weekday'] = product_data['ds'].dt.weekday
        product_data['is_weekend'] = (product_data['weekday'] >= 5).astype(int)
        product_data['day_of_year'] = product_data['ds'].dt.dayofyear
        
        # Moving averages
        for window in [7, 14, 30]:
            product_data[f'ma_{window}'] = product_data['y'].rolling(window=window, min_periods=1).mean()
        
        # Lag features
        for lag in [1, 7, 14, 30]:
            product_data[f'lag_{lag}'] = product_data['y'].shift(lag)
        
        self.logger.info(f"Prepared time series data for {product_id}: {len(product_data)} days")
        return product_data
    
    @log_execution
    def train_prophet_model(self, ts_data: pd.DataFrame, product_id: str) -> Prophet:
        """
        Train Prophet model for time series forecasting
        
        Args:
            ts_data: Time series data
            product_id: Product identifier
            
        Returns:
            Trained Prophet model
        """
        # Prepare data for Prophet (needs 'ds' and 'y' columns)
        prophet_data = ts_data[['ds', 'y']].copy()
        
        # Initialize Prophet model
        model = Prophet(
            seasonality_mode=self.seasonality_mode,
            interval_width=self.confidence_interval,
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False
        )
        
        # Add custom seasonalities
        model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
        
        # Add holidays effect (you can customize this)
        # model.add_country_holidays(country_name='US')
        
        # Fit the model
        model.fit(prophet_data)
        
        self.logger.info(f"Trained Prophet model for {product_id}")
        return model
    
    @log_execution
    def train_arima_model(self, ts_data: pd.DataFrame, product_id: str) -> ARIMA:
        """
        Train ARIMA model with automatic parameter selection
        
        Args:
            ts_data: Time series data
            product_id: Product identifier
            
        Returns:
            Trained ARIMA model
        """
        # Prepare data
        y = ts_data['y'].values
        
        # Check stationarity
        adf_result = adfuller(y)
        is_stationary = adf_result[1] <= 0.05
        
        # Differencing if needed
        d = 0 if is_stationary else 1
        
        # Simple parameter selection (can be enhanced with grid search)
        best_aic = float('inf')
        best_params = (1, d, 1)
        
        for p in range(0, 3):
            for q in range(0, 3):
                try:
                    model = ARIMA(y, order=(p, d, q))
                    fitted_model = model.fit()
                    
                    if fitted_model.aic < best_aic:
                        best_aic = fitted_model.aic
                        best_params = (p, d, q)
                        
                except Exception:
                    continue
        
        # Train final model with best parameters
        final_model = ARIMA(y, order=best_params)
        fitted_model = final_model.fit()
        
        self.logger.info(f"Trained ARIMA{best_params} model for {product_id}, AIC: {best_aic:.2f}")
        return fitted_model
    
    @log_execution
    def train_ml_model(self, ts_data: pd.DataFrame, product_id: str) -> Tuple[RandomForestRegressor, StandardScaler]:
        """
        Train ML model (Random Forest) for forecasting
        
        Args:
            ts_data: Time series data with features
            product_id: Product identifier
            
        Returns:
            Tuple of (trained model, scaler)
        """
        # Select features
        feature_columns = [
            'year', 'month', 'day', 'weekday', 'is_weekend', 'day_of_year',
            'ma_7', 'ma_14', 'ma_30', 'lag_1', 'lag_7', 'lag_14', 'lag_30'
        ]
        
        # Filter available features
        available_features = [col for col in feature_columns if col in ts_data.columns]
        
        # Prepare data
        X = ts_data[available_features].fillna(0)
        y = ts_data['y']
        
        # Remove rows where target is nan or features are all zero
        valid_rows = ~(y.isna() | (X.sum(axis=1) == 0))
        X = X[valid_rows]
        y = y[valid_rows]
        
        if len(X) < 30:  # Need minimum data for training
            raise ValueError(f"Insufficient data for ML model training: {len(X)} samples")
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Random Forest model
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_scaled, y)
        
        # Store feature names
        self.feature_columns = available_features
        
        self.logger.info(f"Trained Random Forest model for {product_id} with {len(available_features)} features")
        return model, scaler
    
    @log_execution
    def generate_forecast(self, model, model_type: str, ts_data: pd.DataFrame, 
                         horizon: int, scaler: Optional[StandardScaler] = None) -> pd.DataFrame:
        """
        Generate forecast using trained model
        
        Args:
            model: Trained model
            model_type: Type of model ('prophet', 'arima', 'rf')
            ts_data: Historical time series data
            horizon: Forecast horizon in days
            scaler: Scaler for ML models
            
        Returns:
            Forecast DataFrame
        """
        if model_type == 'prophet':
            # Create future dataframe
            future = model.make_future_dataframe(periods=horizon)
            forecast = model.predict(future)
            
            # Extract forecast period
            forecast_df = forecast.tail(horizon)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
            forecast_df.columns = ['ds', 'forecast', 'lower_bound', 'upper_bound']
            
        elif model_type == 'arima':
            # Generate ARIMA forecast
            forecast_result = model.forecast(steps=horizon)
            conf_int = model.get_forecast(steps=horizon).conf_int()
            
            # Create forecast dataframe
            last_date = ts_data['ds'].max()
            future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=horizon, freq='D')
            
            forecast_df = pd.DataFrame({
                'ds': future_dates,
                'forecast': forecast_result,
                'lower_bound': conf_int.iloc[:, 0],
                'upper_bound': conf_int.iloc[:, 1]
            })
            
        elif model_type == 'rf':
            # Generate features for future dates
            last_date = ts_data['ds'].max()
            future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=horizon, freq='D')
            
            # Create future dataframe with features
            future_df = pd.DataFrame({'ds': future_dates})
            future_df['year'] = future_df['ds'].dt.year
            future_df['month'] = future_df['ds'].dt.month
            future_df['day'] = future_df['ds'].dt.day
            future_df['weekday'] = future_df['ds'].dt.weekday
            future_df['is_weekend'] = (future_df['weekday'] >= 5).astype(int)
            future_df['day_of_year'] = future_df['ds'].dt.dayofyear
            
            # Add lag and moving average features (using last known values)
            last_values = ts_data.tail(30)['y'].values
            for i in range(horizon):
                row_features = []
                
                # Add basic time features
                for col in ['year', 'month', 'day', 'weekday', 'is_weekend', 'day_of_year']:
                    if col in self.feature_columns:
                        row_features.append(future_df.iloc[i][col])
                
                # Add moving averages and lags (simplified approach)
                recent_avg = np.mean(last_values[-7:]) if len(last_values) >= 7 else 0
                for col in self.feature_columns:
                    if 'ma_' in col or 'lag_' in col:
                        row_features.append(recent_avg)
                
                # Make prediction
                if scaler:
                    features_scaled = scaler.transform([row_features])
                    pred = model.predict(features_scaled)[0]
                else:
                    pred = model.predict([row_features])[0]
                
                future_df.loc[i, 'forecast'] = max(0, pred)  # Ensure non-negative
            
            # Add confidence intervals (simplified)
            future_df['lower_bound'] = future_df['forecast'] * 0.8
            future_df['upper_bound'] = future_df['forecast'] * 1.2
            
            forecast_df = future_df[['ds', 'forecast', 'lower_bound', 'upper_bound']]
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Ensure non-negative forecasts
        for col in ['forecast', 'lower_bound', 'upper_bound']:
            forecast_df[col] = forecast_df[col].clip(lower=0)
        
        return forecast_df
    
    @log_execution
    def train_models(self, product_id: str, start_date: Optional[str] = None, 
                    end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Train all forecasting models for a specific product
        
        Args:
            product_id: Product ID to train models for
            start_date: Training data start date
            end_date: Training data end date
            
        Returns:
            Training results
        """
        # Load and prepare data
        sales_data = self.load_sales_data(product_id, start_date, end_date)
        ts_data = self.prepare_time_series_data(sales_data, product_id)
        
        # Initialize results
        results = {
            'product_id': product_id,
            'training_samples': len(ts_data),
            'date_range': (ts_data['ds'].min(), ts_data['ds'].max()),
            'models_trained': [],
            'training_errors': {}
        }
        
        trained_models = {}
        
        # Train each model type
        for model_type in self.models:
            try:
                if model_type == 'prophet':
                    model = self.train_prophet_model(ts_data, product_id)
                    trained_models[model_type] = model
                    
                elif model_type == 'arima':
                    model = self.train_arima_model(ts_data, product_id)
                    trained_models[model_type] = model
                    
                elif model_type == 'rf':
                    model, scaler = self.train_ml_model(ts_data, product_id)
                    trained_models[model_type] = model
                    self.scalers[f"{product_id}_{model_type}"] = scaler
                
                results['models_trained'].append(model_type)
                self.logger.info(f"Successfully trained {model_type} model for {product_id}")
                
            except Exception as e:
                error_msg = f"Failed to train {model_type} model: {str(e)}"
                results['training_errors'][model_type] = error_msg
                self.logger.error(error_msg)
        
        # Store trained models
        self.trained_models[product_id] = trained_models
        
        # Mark as trained if at least one model succeeded
        if results['models_trained']:
            self.is_trained = True
            self.training_date = datetime.now()
            results['success'] = True
        else:
            results['success'] = False
        
        self.logger.info(f"Model training completed for {product_id}: {len(results['models_trained'])} models trained")
        return results
    
    @log_execution
    def forecast_product_demand(self, product_id: str, horizon: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """
        Generate demand forecast for a specific product using all trained models
        
        Args:
            product_id: Product ID
            horizon: Forecast horizon in days
            
        Returns:
            Dictionary with forecasts from each model
        """
        if product_id not in self.trained_models:
            raise ValueError(f"No trained models found for product {product_id}")
        
        horizon = horizon or self.forecast_horizon
        
        # Load recent data for context
        sales_data = self.load_sales_data(product_id)
        ts_data = self.prepare_time_series_data(sales_data, product_id)
        
        forecasts = {}
        
        # Generate forecasts from each trained model
        for model_type, model in self.trained_models[product_id].items():
            try:
                scaler = self.scalers.get(f"{product_id}_{model_type}")
                forecast_df = self.generate_forecast(model, model_type, ts_data, horizon, scaler)
                forecasts[model_type] = forecast_df
                
                self.logger.info(f"Generated {model_type} forecast for {product_id}")
                
            except Exception as e:
                self.logger.error(f"Failed to generate {model_type} forecast for {product_id}: {e}")
        
        return forecasts
    
    @log_execution
    def ensemble_forecast(self, forecasts: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Create ensemble forecast by combining multiple model predictions
        
        Args:
            forecasts: Dictionary of forecasts from different models
            
        Returns:
            Ensemble forecast DataFrame
        """
        if not forecasts:
            raise ValueError("No forecasts provided for ensemble")
        
        # Combine forecasts
        ensemble_df = None
        
        for model_type, forecast_df in forecasts.items():
            if ensemble_df is None:
                ensemble_df = forecast_df[['ds']].copy()
                ensemble_df[f'{model_type}_forecast'] = forecast_df['forecast']
            else:
                ensemble_df[f'{model_type}_forecast'] = forecast_df['forecast']
        
        # Calculate ensemble prediction (simple average)
        forecast_cols = [col for col in ensemble_df.columns if col.endswith('_forecast')]
        ensemble_df['ensemble_forecast'] = ensemble_df[forecast_cols].mean(axis=1)
        
        # Calculate confidence intervals
        ensemble_df['ensemble_lower'] = ensemble_df[forecast_cols].min(axis=1)
        ensemble_df['ensemble_upper'] = ensemble_df[forecast_cols].max(axis=1)
        
        self.logger.info(f"Created ensemble forecast using {len(forecast_cols)} models")
        return ensemble_df
    
    @log_execution
    def save_forecast_results(self, product_id: str, forecasts: Dict[str, pd.DataFrame]):
        """
        Save forecast results to database
        
        Args:
            product_id: Product ID
            forecasts: Dictionary of forecasts
        """
        try:
            for model_name, forecast_df in forecasts.items():
                # Prepare data for database
                db_data = forecast_df.copy()
                db_data['product_id'] = product_id
                db_data['model_name'] = model_name
                db_data['model_version'] = self.model_version
                db_data['forecast_horizon_days'] = len(forecast_df)
                db_data['predicted_demand'] = db_data['forecast']
                db_data['confidence_interval_lower'] = db_data.get('lower_bound', 0)
                db_data['confidence_interval_upper'] = db_data.get('upper_bound', 0)
                db_data['forecast_date'] = db_data['ds']
                db_data['accuracy_score'] = 0.0  # Placeholder for future evaluation
                
                # Select columns for database
                db_columns = [
                    'product_id', 'forecast_date', 'forecast_horizon_days',
                    'predicted_demand', 'confidence_interval_lower', 'confidence_interval_upper',
                    'model_name', 'model_version', 'accuracy_score'
                ]
                
                db_data = db_data[db_columns]
                
                # Insert to database
                self.db_manager.insert_dataframe(
                    db_data, 'demand_forecasts',
                    schema='retail_analytics', if_exists='append'
                )
            
            self.logger.info(f"Saved forecast results for {product_id}")
            
        except Exception as e:
            self.logger.error(f"Failed to save forecast results: {e}")
    
    @log_execution
    def forecast_next_30_days(self, product_id: str) -> Dict[str, Any]:
        """
        Convenience method to forecast next 30 days for a product
        
        Args:
            product_id: Product ID
            
        Returns:
            Complete forecast results
        """
        # Train models if not already trained
        if product_id not in self.trained_models:
            training_results = self.train_models(product_id)
            if not training_results['success']:
                raise ValueError(f"Failed to train models for {product_id}")
        
        # Generate forecasts
        forecasts = self.forecast_product_demand(product_id, 30)
        
        # Create ensemble
        ensemble = self.ensemble_forecast(forecasts)
        
        # Save results
        self.save_forecast_results(product_id, forecasts)
        
        return {
            'product_id': product_id,
            'forecast_horizon': 30,
            'individual_forecasts': forecasts,
            'ensemble_forecast': ensemble,
            'models_used': list(forecasts.keys())
        }


if __name__ == "__main__":
    # Test demand forecasting
    forecaster = DemandForecaster()
    
    try:
        # Test with a sample product (you'll need actual product IDs from your data)
        sample_product_id = "PROD_000001"
        
        # Generate forecast
        results = forecaster.forecast_next_30_days(sample_product_id)
        
        print("Demand Forecasting completed successfully!")
        print(f"Product: {results['product_id']}")
        print(f"Models used: {results['models_used']}")
        print(f"Forecast horizon: {results['forecast_horizon']} days")
        
        # Print sample forecast
        ensemble = results['ensemble_forecast']
        print(f"\nSample forecast (first 5 days):")
        for i in range(min(5, len(ensemble))):
            date = ensemble.iloc[i]['ds'].strftime('%Y-%m-%d')
            forecast = ensemble.iloc[i]['ensemble_forecast']
            print(f"  {date}: {forecast:.1f} units")
    except Exception as e:
        print(f"Demand forecasting failed: {e}")

    def save_model(self, filepath: str):
        """Save all trained models and components"""
        model_data = {
            'models': self.models,
            'scalers': self.scalers,
            'model_type': self.model_type,
            'forecast_horizon': self.forecast_horizon,
            'confidence_interval': self.confidence_interval,
            'feature_columns': self.feature_columns,
            'feature_importance': self.feature_importance,
            'model_performance': self.model_performance
        }

        joblib.dump(model_data, filepath)
        logger.info(f"Demand forecasting models saved to {filepath}")

    def load_model(self, filepath: str):
        """Load trained models and components"""
        model_data = joblib.load(filepath)

        self.models = model_data['models']
        self.scalers = model_data['scalers']
        self.model_type = model_data['model_type']
        self.forecast_horizon = model_data['forecast_horizon']
        self.confidence_interval = model_data['confidence_interval']
        self.feature_columns = model_data['feature_columns']
        self.feature_importance = model_data['feature_importance']
        self.model_performance = model_data['model_performance']

        logger.info(f"Demand forecasting models loaded from {filepath}")

    def plot_forecast(self, entity_id: str, periods: int = 30) -> None:
        """
        Plot forecast results with confidence intervals

        Args:
            entity_id: Entity to plot forecast for
            periods: Number of periods to forecast
        """
        if not VISUALIZATION_AVAILABLE:
            logger.warning("Matplotlib not available - cannot generate plots")
            return

        if entity_id not in self.forecasts:
            raise ValueError(f"No forecast available for entity: {entity_id}")

        forecast_df = self.forecasts[entity_id]

        # Plot settings
        plt.figure(figsize=(10, 6))
        plt.plot(forecast_df['date'], forecast_df['forecast'], label='Forecast', color='blue')
        plt.fill_between(
            forecast_df['date'],
            forecast_df['forecast_lower'],
            forecast_df['forecast_upper'],
            color='blue', alpha=0.2, label='Confidence Interval'
        )
        plt.title(f"Demand Forecast for {entity_id}")
        plt.xlabel("Date")
        plt.ylabel("Forecasted Quantity")
        plt.legend()
        plt.grid()
        plt.tight_layout()

        # Save or show plot
        plt_file = f"forecast_plot_{entity_id}.png"
        plt.savefig(plt_file)
        logger.info(f"Forecast plot saved to {plt_file}")
        plt.show()


# Convenience function for quick forecasting
def forecast_demand(sales_df: pd.DataFrame,
                    product_df: Optional[pd.DataFrame] = None,
                    days_ahead: int = 30,
                    model_type: str = 'prophet') -> Dict[str, pd.DataFrame]:
    """
    Quick demand forecasting function

    Args:
        sales_df: Sales transaction data
        product_df: Optional product data
        days_ahead: Days to forecast
        model_type: Forecasting model type

    Returns:
        Dictionary of forecasts by entity
    """
    forecaster = DemandForecaster(model_type=model_type, forecast_horizon=days_ahead)

    # Prepare data
    forecaster.prepare_time_series_data(sales_df, product_df, aggregate_level='product')

    # Train models
    forecaster.train_all_models()

    # Generate forecasts
    return forecaster.generate_all_forecasts()
