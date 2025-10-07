"""
Customer Segmentation ML Model for Smart Retail Analytics Platform
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from ..utils.logger import get_logger, LoggerMixin, log_execution, log_ml_metrics
from ..utils.config_loader import get_ml_config
from ..utils.database import get_database_manager

logger = get_logger(__name__)


class CustomerSegmentation(LoggerMixin):
    """Customer Segmentation using RFM Analysis + K-Means Clustering"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize customer segmentation model
        
        Args:
            config: Model configuration
        """
        self.config = config or get_ml_config('customer_segmentation')
        self.db_manager = get_database_manager()
        
        # Model parameters
        self.n_clusters = self.config.get('n_clusters', 5)
        self.random_state = self.config.get('random_state', 42)
        self.rfm_weights = self.config.get('rfm_weights', [1, 1, 1])
        
        # Model components
        self.kmeans_model = None
        self.scaler = None
        self.rfm_scaler = None
        self.feature_names = None
        self.segment_profiles = None
        
        # Model metadata
        self.model_version = "v1.0.0"
        self.training_date = None
        self.is_trained = False
        
        self.logger.info(f"Customer segmentation model initialized with {self.n_clusters} clusters")
    
    @log_execution
    def load_customer_data(self, start_date: Optional[str] = None, 
                          end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Load customer transaction data for analysis
        
        Args:
            start_date: Start date for data (YYYY-MM-DD)
            end_date: End date for data (YYYY-MM-DD)
            
        Returns:
            Customer transaction DataFrame
        """
        # Default date range: last 2 years
        if not end_date:
            end_date = datetime.now().strftime('%Y-%m-%d')
        if not start_date:
            start_date = (datetime.now() - timedelta(days=730)).strftime('%Y-%m-%d')
        
        query = """
        SELECT 
            c.customer_id,
            c.first_name,
            c.last_name,
            c.email,
            c.registration_date,
            c.customer_segment as current_segment,
            s.transaction_date,
            s.total_amount,
            s.quantity
        FROM retail_analytics.customers c
        LEFT JOIN retail_analytics.sales_transactions s ON c.customer_id = s.customer_id
        WHERE s.transaction_date BETWEEN %s AND %s
        ORDER BY c.customer_id, s.transaction_date
        """
        
        df = self.db_manager.execute_query(query, {'start_date': start_date, 'end_date': end_date})
        
        self.logger.info(f"Loaded transaction data for {df['customer_id'].nunique()} customers")
        return df
    
    @log_execution
    def calculate_rfm_features(self, df: pd.DataFrame, reference_date: Optional[str] = None) -> pd.DataFrame:
        """
        Calculate RFM (Recency, Frequency, Monetary) features
        
        Args:
            df: Customer transaction data
            reference_date: Reference date for recency calculation
            
        Returns:
            DataFrame with RFM features
        """
        if not reference_date:
            reference_date = datetime.now().date()
        else:
            reference_date = pd.to_datetime(reference_date).date()
        
        # Ensure transaction_date is datetime
        df['transaction_date'] = pd.to_datetime(df['transaction_date'])
        
        # Calculate RFM metrics
        rfm_features = df.groupby('customer_id').agg({
            'transaction_date': [
                lambda x: (reference_date - x.max().date()).days,  # Recency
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
        rfm_features['avg_quantity_per_order'] = rfm_features['total_quantity'] / rfm_features['frequency_count']
        
        # Handle edge cases
        rfm_features = rfm_features.fillna(0)
        rfm_features['recency_days'] = rfm_features['recency_days'].clip(lower=0)
        
        self.logger.info(f"Calculated RFM features for {len(rfm_features)} customers")
        return rfm_features
    
    @log_execution
    def create_rfm_scores(self, rfm_df: pd.DataFrame) -> pd.DataFrame:
        """
        Create RFM scores using quintile-based scoring
        
        Args:
            rfm_df: DataFrame with RFM features
            
        Returns:
            DataFrame with RFM scores
        """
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
        score_cols = ['recency_score', 'frequency_score', 'monetary_score']
        for col in score_cols:
            rfm_scored[col] = rfm_scored[col].astype(int)
        
        # Calculate weighted RFM score
        weights = np.array(self.rfm_weights)
        weights = weights / weights.sum()  # Normalize weights
        
        rfm_scored['rfm_score'] = (
            rfm_scored['recency_score'] * weights[0] +
            rfm_scored['frequency_score'] * weights[1] +
            rfm_scored['monetary_score'] * weights[2]
        )
        
        # Create RFM segments based on scores
        rfm_scored['rfm_segment'] = (
            rfm_scored['recency_score'].astype(str) +
            rfm_scored['frequency_score'].astype(str) +
            rfm_scored['monetary_score'].astype(str)
        )
        
        self.logger.info("Created RFM scores using quintile-based method")
        return rfm_scored
    
    @log_execution
    def prepare_features_for_clustering(self, rfm_df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare features for K-Means clustering
        
        Args:
            rfm_df: DataFrame with RFM features
            
        Returns:
            Tuple of (scaled_features, feature_names)
        """
        # Select features for clustering
        clustering_features = [
            'recency_days', 'frequency_count', 'monetary_total',
            'avg_order_value', 'total_quantity'
        ]
        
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
        
        self.feature_names = available_features
        self.logger.info(f"Prepared {X_scaled.shape[1]} features for clustering: {available_features}")
        
        return X_scaled, available_features
    
    @log_execution
    def find_optimal_clusters(self, X: np.ndarray, max_clusters: int = 10) -> Dict[str, Any]:
        """
        Find optimal number of clusters using elbow method and silhouette score
        
        Args:
            X: Feature matrix
            max_clusters: Maximum number of clusters to test
            
        Returns:
            Dictionary with optimization results
        """
        inertias = []
        silhouette_scores = []
        calinski_scores = []
        k_range = range(2, min(max_clusters + 1, len(X)))
        
        for k in k_range:
            # Fit KMeans
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            cluster_labels = kmeans.fit_predict(X)
            
            # Calculate metrics
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(X, cluster_labels))
            calinski_scores.append(calinski_harabasz_score(X, cluster_labels))
        
        # Find optimal k using silhouette score
        optimal_idx = np.argmax(silhouette_scores)
        optimal_k = list(k_range)[optimal_idx]
        
        results = {
            'k_range': list(k_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'calinski_scores': calinski_scores,
            'optimal_k': optimal_k,
            'optimal_silhouette': silhouette_scores[optimal_idx]
        }
        
        self.logger.info(f"Optimal number of clusters: {optimal_k} (silhouette score: {silhouette_scores[optimal_idx]:.3f})")
        
        return results
    
    @log_execution
    def train_model(self, rfm_df: pd.DataFrame, optimize_clusters: bool = True) -> Dict[str, Any]:
        """
        Train the customer segmentation model
        
        Args:
            rfm_df: DataFrame with RFM features
            optimize_clusters: Whether to optimize number of clusters
            
        Returns:
            Training results
        """
        # Prepare features
        X_scaled, feature_names = self.prepare_features_for_clustering(rfm_df)
        
        # Find optimal clusters if requested
        if optimize_clusters:
            optimization_results = self.find_optimal_clusters(X_scaled)
            self.n_clusters = optimization_results['optimal_k']
            self.logger.info(f"Updated cluster count to optimal value: {self.n_clusters}")
        
        # Train KMeans model
        self.kmeans_model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=20,
            max_iter=300
        )
        
        cluster_labels = self.kmeans_model.fit_predict(X_scaled)
        
        # Calculate performance metrics
        silhouette_avg = silhouette_score(X_scaled, cluster_labels)
        calinski_score = calinski_harabasz_score(X_scaled, cluster_labels)
        
        # Add cluster labels to dataframe
        rfm_df_clustered = rfm_df.copy()
        rfm_df_clustered['cluster'] = cluster_labels
        
        # Create segment profiles
        self.segment_profiles = self._create_segment_profiles(rfm_df_clustered)
        
        # Mark as trained
        self.is_trained = True
        self.training_date = datetime.now()
        
        # Training results
        results = {
            'n_clusters': self.n_clusters,
            'n_samples': len(rfm_df),
            'n_features': len(feature_names),
            'silhouette_score': silhouette_avg,
            'calinski_harabasz_score': calinski_score,
            'inertia': self.kmeans_model.inertia_,
            'feature_names': feature_names,
            'segment_profiles': self.segment_profiles,
            'training_date': self.training_date.isoformat()
        }
        
        # Log metrics
        log_ml_metrics('CustomerSegmentation', {
            'silhouette_score': silhouette_avg,
            'calinski_harabasz_score': calinski_score,
            'n_clusters': self.n_clusters
        })
        
        self.logger.info(f"Model training completed - Silhouette Score: {silhouette_avg:.3f}")
        
        return results
    
    def _create_segment_profiles(self, df_clustered: pd.DataFrame) -> Dict[int, Dict[str, Any]]:
        """Create profiles for each customer segment"""
        profiles = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_data = df_clustered[df_clustered['cluster'] == cluster_id]
            
            profile = {
                'cluster_id': cluster_id,
                'size': len(cluster_data),
                'percentage': len(cluster_data) / len(df_clustered) * 100,
                'avg_recency_days': cluster_data['recency_days'].mean(),
                'avg_frequency': cluster_data['frequency_count'].mean(),
                'avg_monetary': cluster_data['monetary_total'].mean(),
                'avg_order_value': cluster_data['avg_order_value'].mean(),
                'rfm_scores': {
                    'recency': cluster_data['recency_score'].mean() if 'recency_score' in cluster_data.columns else None,
                    'frequency': cluster_data['frequency_score'].mean() if 'frequency_score' in cluster_data.columns else None,
                    'monetary': cluster_data['monetary_score'].mean() if 'monetary_score' in cluster_data.columns else None
                }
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
    
    @log_execution
    def predict(self, rfm_df: pd.DataFrame) -> np.ndarray:
        """
        Predict customer segments for new data
        
        Args:
            rfm_df: DataFrame with RFM features
            
        Returns:
            Array of cluster predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Prepare features (same as training)
        X = rfm_df[self.feature_names].values
        X = np.nan_to_num(X, nan=0, posinf=np.finfo(np.float64).max, neginf=0)
        X_scaled = self.scaler.transform(X)
        
        # Predict clusters
        predictions = self.kmeans_model.predict(X_scaled)
        
        self.logger.info(f"Generated predictions for {len(predictions)} customers")
        return predictions
    
    @log_execution
    def fit_predict(self, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Complete workflow: load data, train model, and predict
        
        Args:
            start_date: Start date for data
            end_date: End date for data
            
        Returns:
            Complete results including data and predictions
        """
        # Load data
        transaction_data = self.load_customer_data(start_date, end_date)
        
        if transaction_data.empty:
            raise ValueError("No transaction data available for the specified date range")
        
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
            lambda x: self.segment_profiles[x]['segment_name']
        )
        
        # Save results to database
        self._save_segmentation_results(results_df)
        
        return {
            'training_results': training_results,
            'segmentation_data': results_df,
            'n_customers_segmented': len(results_df)
        }
    
    def _save_segmentation_results(self, results_df: pd.DataFrame):
        """Save segmentation results to database"""
        try:
            # Prepare data for database
            db_data = results_df[['customer_id', 'predicted_segment']].copy()
            db_data['model_version'] = self.model_version
            db_data['segment_name'] = results_df['segment_name']
            db_data['analysis_date'] = datetime.now().date()
            db_data['confidence_score'] = 1.0  # Placeholder for future confidence scoring
            
            # Save to customer_segmentation table
            self.db_manager.insert_dataframe(
                db_data, 'customer_segmentation', 
                schema='retail_analytics', if_exists='append'
            )
            
            self.logger.info(f"Saved segmentation results for {len(db_data)} customers")
            
        except Exception as e:
            self.logger.error(f"Failed to save segmentation results: {e}")
    
    @log_execution
    def save_model(self, filepath: str) -> bool:
        """
        Save trained model to file
        
        Args:
            filepath: Path to save model
            
        Returns:
            True if successful
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        try:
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
            self.logger.info(f"Model saved to {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            return False
    
    @log_execution
    def load_model(self, filepath: str) -> bool:
        """
        Load trained model from file
        
        Args:
            filepath: Path to model file
            
        Returns:
            True if successful
        """
        try:
            model_data = joblib.load(filepath)
            
            self.kmeans_model = model_data['kmeans_model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.segment_profiles = model_data['segment_profiles']
            self.model_version = model_data.get('model_version', 'unknown')
            self.training_date = model_data.get('training_date')
            
            self.is_trained = True
            self.logger.info(f"Model loaded from {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False


if __name__ == "__main__":
    # Test customer segmentation
    segmentation = CustomerSegmentation()
    
    try:
        # Run complete segmentation workflow
        results = segmentation.fit_predict()
        
        print("Customer Segmentation completed successfully!")
        print(f"Segmented {results['n_customers_segmented']} customers into {results['training_results']['n_clusters']} segments")
        print(f"Silhouette Score: {results['training_results']['silhouette_score']:.3f}")
        
        # Print segment profiles
        for cluster_id, profile in segmentation.segment_profiles.items():
            print(f"\nSegment {cluster_id}: {profile['segment_name']}")
            print(f"  Size: {profile['size']} customers ({profile['percentage']:.1f}%)")
            print(f"  Avg Recency: {profile['avg_recency_days']:.0f} days")
            print(f"  Avg Frequency: {profile['avg_frequency']:.1f} orders")
            print(f"  Avg Monetary: ${profile['avg_monetary']:.2f}")
        
    except Exception as e:
        print(f"Customer segmentation failed: {e}")
        self.scaler = model_data['scaler']
        self.pca = model_data['pca']
        self.n_clusters = model_data['n_clusters']
        self.algorithm = model_data['algorithm']
        self.rfm_weights = model_data['rfm_weights']
        self.segment_profiles = model_data['segment_profiles']
        self.feature_importance = model_data['feature_importance']
        self.cluster_labels = model_data['cluster_labels']

        logger.info(f"Customer segmentation model loaded from {filepath}")

    def plot_segments(self, figsize: Tuple[int, int] = (12, 8)) -> None:
        """
        Plot customer segments visualization

        Args:
            figsize: Figure size for plots
        """
        if not VISUALIZATION_AVAILABLE:
            logger.warning("Matplotlib/Seaborn not available - cannot generate plots")
            return

        if self.rfm_data is None or 'segment' not in self.rfm_data.columns:
            logger.error("No segmentation results available. Run fit_predict first.")
            return

        # Plot settings
        plt.figure(figsize=figsize)
        sns.set_theme(style="whitegrid")

        # Segment size distribution
        plt.subplot(2, 2, 1)
        sns.barplot(
            x=list(range(len(self.segment_profiles))),
            y=[profile['size'] for profile in self.segment_profiles.values()],
            palette='viridis'
        )
        plt.title("Segment Size Distribution")
        plt.xlabel("Segment ID")
        plt.ylabel("Number of Customers")

        # Average RFM values by segment
        rfm_means = self.rfm_data.groupby('cluster')[
            'recency_days', 'frequency', 'monetary_value', 'avg_order_value',
            'customer_lifetime_value', 'rfm_score'
        ].mean().reset_index()

        plt.subplot(2, 2, 2)
        sns.barplot(
            x='cluster',
            y='recency_days',
            data=rfm_means,
            palette='viridis'
        )
        plt.title("Average Recency by Segment")
        plt.xlabel("Segment ID")
        plt.ylabel("Average Recency (days)")

        plt.subplot(2, 2, 3)
        sns.barplot(
            x='cluster',
            y='frequency',
            data=rfm_means,
            palette='viridis'
        )
        plt.title("Average Frequency by Segment")
        plt.xlabel("Segment ID")
        plt.ylabel("Average Frequency")

        plt.subplot(2, 2, 4)
        sns.barplot(
            x='cluster',
            y='monetary_value',
            data=rfm_means,
            palette='viridis'
        )
        plt.title("Average Monetary Value by Segment")
        plt.xlabel("Segment ID")
        plt.ylabel("Average Monetary Value")

        plt.tight_layout()
        plt.show()

        logger.info("Segment plots generated")
        return


# Convenience function for quick segmentation
def segment_customers(transactions_df: pd.DataFrame,
                    customer_df: Optional[pd.DataFrame] = None,
                    n_clusters: int = 5) -> Tuple[pd.DataFrame, Dict[int, Dict[str, Any]]]:
    """
    Quick customer segmentation function

    Args:
        transactions_df: Transaction data
        customer_df: Optional customer data
        n_clusters: Number of segments

    Returns:
        Tuple of (segmented_customers_df, segment_profiles)
    """
    segmenter = CustomerSegmentation(n_clusters=n_clusters)

    # Calculate RFM features
    rfm_df = segmenter.calculate_rfm_features(transactions_df, customer_df)

    # Perform segmentation
    segmenter.fit_predict(rfm_df)

    return rfm_df, segmenter.segment_profiles
