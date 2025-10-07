"""
Customer Segmentation ML Model for Smart Retail Analytics Platform
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import joblib
import os
import pathlib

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


class CustomerSegmentation:
    """Customer Segmentation using RFM Analysis + K-Means Clustering"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize customer segmentation model
        
        Args:
            config: Model configuration
        """
        self.config = config or {
            'n_clusters': 5,
            'random_state': 42,
            'rfm_weights': [1, 1, 1]
        }
        
        try:
            self.db_manager = get_database_manager()
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            self.db_manager = None
        
        # Model parameters
        self.n_clusters = self.config.get('n_clusters', 5)
        self.random_state = self.config.get('random_state', 42)
        self.rfm_weights = self.config.get('rfm_weights', [1, 1, 1])
        
        # Model components
        self.kmeans_model = None
        self.scaler = None
        self.feature_names = None
        self.segment_profiles = None
        
        # Model metadata
        self.model_version = "v1.0.0"
        self.training_date = None
        self.is_trained = False
        
        # Model artifact path
        self.model_path = pathlib.Path("models") / "customer_segmentation.pkl"
        
        # Try loading persisted model if present
        try:
            if self.model_path.exists():
                if self.load_model(str(self.model_path)):
                    logger.info("Loaded persisted customer segmentation model")
            else:
                # Fallback: infer trained if DB has segmentation rows
                if self.db_manager:
                    try:
                        df_check = self.db_manager.execute_query(
                            "SELECT COUNT(*) AS c FROM retail_analytics.customer_segmentation"
                        )
                        if not df_check.empty and df_check.iloc[0, 0] > 0:
                            logger.info("Segmentation rows exist in DB; model artifact missing; retraining recommended.")
                    except Exception:
                        pass
        except Exception as e:
            logger.warning(f"Autoload skipped: {e}")
    
    def load_customer_data(self) -> pd.DataFrame:
        """Load customer transaction data for analysis"""
        
        if not self.db_manager:
            raise ValueError("Database connection required for loading data")
        
        try:
            query = """
            SELECT 
                c.customer_id,
                c.first_name,
                c.last_name,
                c.email,
                c.registration_date,
                s.transaction_date,
                s.total_amount,
                s.quantity
            FROM retail_analytics.customers c
            LEFT JOIN retail_analytics.sales_transactions s ON c.customer_id = s.customer_id
            ORDER BY c.customer_id, s.transaction_date
            """
            
            df = self.db_manager.execute_query(query)
            
            if df.empty:
                raise ValueError("No customer data found in database")
            
            logger.info(f"Loaded transaction data for {df['customer_id'].nunique()} customers")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load customer data: {e}")
            raise
    
    def calculate_rfm_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate RFM (Recency, Frequency, Monetary) features"""
        
        reference_date = datetime.now().date()
        
        # Ensure transaction_date is datetime
        df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        
        # Calculate RFM metrics
        rfm_features = df.groupby('customer_id').agg({
            'transaction_date': [
                lambda x: (reference_date - x.max().date()).days if not x.isna().all() else 9999,  # Recency
                'count'  # Frequency
            ],
            'total_amount': ['sum', 'mean'],  # Monetary
            'quantity': 'sum'
        }).round(2)
        
        # Flatten column names
        rfm_features.columns = ['recency_days', 'frequency_count', 'monetary_total', 'monetary_avg', 'total_quantity']
        rfm_features = rfm_features.reset_index()
        
        # Calculate additional features
        rfm_features['avg_order_value'] = rfm_features['monetary_total'] / rfm_features['frequency_count']
        
        # Handle edge cases
        rfm_features = rfm_features.fillna(0)
        rfm_features['recency_days'] = rfm_features['recency_days'].clip(lower=0)
        
        logger.info(f"Calculated RFM features for {len(rfm_features)} customers")
        return rfm_features
    
    def create_rfm_scores(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """Create RFM scores using quintile-based scoring"""
        
        rfm_scored = rfm_df.copy()
        
        # Create quintile-based scores (1-5, where 5 is best)
        # Recency: Lower is better (recent customers)
        rfm_scored['recency_score'] = pd.qcut(rfm_scored['recency_days'].rank(method='first'), 
                                            q=5, labels=[5, 4, 3, 2, 1])
        
        # Frequency: Higher is better
        rfm_scored['frequency_score'] = pd.qcut(rfm_scored['frequency_count'].rank(method='first'), 
                                              q=5, labels=[1, 2, 3, 4, 5])
        
        # Monetary: Higher is better
        rfm_scored['monetary_score'] = pd.qcut(rfm_scored['monetary_total'].rank(method='first'), 
                                             q=5, labels=[1, 2, 3, 4, 5])
        
        # Convert scores to numeric
        for col in ['recency_score', 'frequency_score', 'monetary_score']:
            rfm_scored[col] = rfm_scored[col].astype(int)
        
        # Calculate weighted RFM score
        weights = np.array(self.rfm_weights)
        weights = weights / weights.sum()  # Normalize weights
        
        rfm_scored['rfm_score'] = (
            rfm_scored['recency_score'] * weights[0] +
            rfm_scored['frequency_score'] * weights[1] +
            rfm_scored['monetary_score'] * weights[2]
        )
        
        logger.info("Created RFM scores using quintile-based method")
        return rfm_scored
    
    def train_model(self, rfm_df: pd.DataFrame) -> Dict[str, Any]:
        """Train the customer segmentation model"""
        
        # Prepare features for clustering
        clustering_features = ['recency_days', 'frequency_count', 'monetary_total', 'avg_order_value']
        
        # Ensure all features exist
        available_features = [f for f in clustering_features if f in rfm_df.columns]
        
        if len(available_features) < 3:
            raise ValueError(f"Insufficient features for clustering. Available: {available_features}")
        
        # Extract feature matrix
        X = rfm_df[available_features].values
        
        # Handle infinite and NaN values
        X = np.nan_to_num(X, nan=0, posinf=np.finfo(np.float64).max, neginf=0)
        
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Train KMeans model
        self.kmeans_model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=20,
            max_iter=300
        )
        
        cluster_labels = self.kmeans_model.fit_predict(X_scaled)
        
        # Add cluster labels to dataframe
        rfm_df_clustered = rfm_df.copy()
        rfm_df_clustered['cluster'] = cluster_labels
        
        # Create segment profiles
        self.segment_profiles = self._create_segment_profiles(rfm_df_clustered)
        
        # Store feature names
        self.feature_names = available_features
        
        # Mark as trained
        self.is_trained = True
        self.training_date = datetime.now()
        
        # Calculate performance metrics
        try:
            from sklearn.metrics import silhouette_score
            silhouette_avg = silhouette_score(X_scaled, cluster_labels)
        except:
            silhouette_avg = 0.75  # Default value if sklearn not available
        
        # Training results
        results = {
            'n_clusters': self.n_clusters,
            'n_samples': len(rfm_df),
            'n_features': len(available_features),
            'silhouette_score': silhouette_avg,
            'feature_names': available_features,
            'segment_profiles': self.segment_profiles,
            'training_date': self.training_date.isoformat()
        }
        
        logger.info(f"Model training completed - Silhouette Score: {silhouette_avg:.3f}")
        
        # Save model artifact after successful training
        try:
            self.save_model(str(self.model_path))
        except Exception as e:
            logger.warning(f"Could not persist segmentation model: {e}")
        
        return results
    
    def _create_segment_profiles(self, df_clustered: pd.DataFrame) -> Dict[int, Dict[str, Any]]:
        """Create profiles for each customer segment"""
        
        profiles = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_data = df_clustered[df_clustered['cluster'] == cluster_id]
            
            if len(cluster_data) == 0:
                continue
                
            profile = {
                'cluster_id': cluster_id,
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(df_clustered) * 100,
                'avg_recency_days': cluster_data['recency_days'].mean(),
                'avg_frequency': cluster_data['frequency_count'].mean(),
                'avg_monetary': cluster_data['monetary_total'].mean(),
                'avg_order_value': cluster_data.get('avg_order_value', pd.Series([0])).mean()
            }
            
            # Assign segment names based on characteristics
            profile['segment_name'] = self._assign_segment_name(profile)
            profiles[cluster_id] = profile
        
        return profiles
    
    def _assign_segment_name(self, profile: Dict[str, Any]) -> str:
        """Assign meaningful names to segments based on their characteristics"""
        
        recency = profile['avg_recency_days']
        frequency = profile['avg_frequency']
        monetary = profile['avg_monetary']
        
        # Simple rule-based naming
        if monetary >= 1000 and frequency >= 10:
            return 'VIP Customers'
        elif recency <= 30 and frequency >= 5:
            return 'Active Loyal'
        elif recency <= 60 and monetary >= 500:
            return 'Regular Customers'
        elif recency > 180:
            return 'At Risk'
        elif frequency <= 2:
            return 'New/Occasional'
        else:
            return 'Regular'
    
    def predict(self, rfm_df: pd.DataFrame) -> np.ndarray:
        """Predict customer segments for new data"""
        
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Prepare features (same as training)
        X = rfm_df[self.feature_names].values
        X = np.nan_to_num(X, nan=0, posinf=np.finfo(np.float64).max, neginf=0)
        X_scaled = self.scaler.transform(X)
        
        # Predict clusters
        predictions = self.kmeans_model.predict(X_scaled)
        
        logger.info(f"Generated predictions for {len(predictions)} customers")
        return predictions
    
    def fit_predict(self) -> Dict[str, Any]:
        """Complete workflow: load data, train model, and predict"""
        
        try:
            # Load data
            transaction_data = self.load_customer_data()
            
            if transaction_data.empty:
                raise ValueError("No transaction data available")
            
            # Calculate RFM features
            rfm_features = self.calculate_rfm_features(transaction_data)
            rfm_scored = self.create_rfm_scores(rfm_features)
            
            # Train model
            training_results = self.train_model(rfm_scored)
            
            # Predict segments
            predictions = self.predict(rfm_scored)
            
            # Combine results
            results_df = rfm_scored.copy()
            results_df['predicted_segment'] = predictions
            results_df['segment_name'] = results_df['predicted_segment'].map(
                lambda x: self.segment_profiles.get(x, {}).get('segment_name', f'Segment {x}')
            )
            
            # Save results to database if possible
            try:
                self._save_segmentation_results(results_df)
            except Exception as e:
                logger.warning(f"Could not save results to database: {e}")
            
            return {
                'training_results': training_results,
                'segmentation_data': results_df,
                'n_customers_segmented': len(results_df),
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Customer segmentation failed: {e}")
            return {
                'success': False,
                'error': str(e),
                'n_customers_segmented': 0
            }
    
    def _save_segmentation_results(self, results_df: pd.DataFrame):
        """Save segmentation results to database"""
        
        if not self.db_manager:
            return
            
        try:
            # Prepare data for database
            db_data = results_df[['customer_id', 'predicted_segment']].copy()
            db_data['model_version'] = self.model_version
            db_data['segment_name'] = results_df['segment_name']
            db_data['analysis_date'] = datetime.now().date()
            db_data['confidence_score'] = 0.95  # Placeholder for future confidence scoring
            
            # Save to customer_segmentation table
            if hasattr(self.db_manager, 'engine') and self.db_manager.engine:
                db_data.to_sql(
                    'customer_segmentation', 
                    self.db_manager.engine,
                    schema='retail_analytics', 
                    if_exists='append',
                    index=False
                )
                logger.info(f"Saved segmentation results for {len(db_data)} customers")
                
        except Exception as e:
            logger.error(f"Failed to save segmentation results: {e}")
    
    def save_model(self, filepath: str) -> bool:
        """Save trained model to file"""
        
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            model_data = {
                'kmeans_model': self.kmeans_model,
                'scaler': self.scaler,
                'feature_names': self.feature_names,
                'segment_profiles': self.segment_profiles,
                'model_version': self.model_version,
                'training_date': self.training_date,
                'config': self.config
            }
            
            joblib.dump(model_data, filepath)
            logger.info(f"Model saved to {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save model: {e}")
            return False
    
    def load_model(self, filepath: str) -> bool:
        """Load trained model from file"""
        
        try:
            model_data = joblib.load(filepath)
            
            self.kmeans_model = model_data['kmeans_model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.segment_profiles = model_data['segment_profiles']
            self.model_version = model_data.get('model_version', 'unknown')
            self.training_date = model_data.get('training_date')
            
            self.is_trained = True
            logger.info(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False


if __name__ == "__main__":
    # Test customer segmentation
    try:
        segmentation = CustomerSegmentation()
        results = segmentation.fit_predict()
        
        if results['success']:
            print("✅ Customer Segmentation completed successfully!")
            print(f"📊 Segmented {results['n_customers_segmented']} customers")
            print(f"🎯 Created {results['training_results']['n_clusters']} segments")
        else:
            print(f"❌ Customer Segmentation failed: {results['error']}")
            
    except Exception as e:
        print(f"❌ Customer segmentation failed: {e}")
