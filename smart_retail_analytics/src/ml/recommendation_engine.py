"""
Recommendation Engine for Smart Retail Analytics Platform
Implements collaborative filtering, content-based filtering, and hybrid recommendations
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix
from typing import Dict, List, Optional, Tuple, Any
import joblib
import warnings

from ..utils.logger import get_logger, log_performance
from ..utils.config_loader import get_ml_config

logger = get_logger(__name__)
warnings.filterwarnings('ignore')


class RecommendationEngine:
    """
    Advanced recommendation system with multiple algorithms

    Features:
    - Collaborative filtering (user-based and item-based)
    - Content-based filtering
    - Matrix factorization (SVD)
    - Hybrid recommendations
    - Cold start handling
    """

    def __init__(self, method: str = 'hybrid', n_recommendations: int = 10):
        """
        Initialize recommendation engine

        Args:
            method: Recommendation method ('collaborative', 'content', 'hybrid', 'matrix_factorization')
            n_recommendations: Default number of recommendations to generate
        """
        self.config = get_ml_config()
        self.method = method
        self.n_recommendations = n_recommendations

        # Model components
        self.user_similarity_matrix = None
        self.item_similarity_matrix = None
        self.content_similarity_matrix = None
        self.svd_model = None
        self.scaler = StandardScaler()
        self.tfidf_vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')

        # Data storage
        self.user_item_matrix = None
        self.product_features = None
        self.interaction_data = None
        self.user_profiles = None
        self.item_profiles = None

        # Recommendation cache
        self.recommendation_cache = {}

    @log_performance()
    def prepare_data(self, sales_df: pd.DataFrame,
                    products_df: pd.DataFrame,
                    customers_df: Optional[pd.DataFrame] = None) -> None:
        """
        Prepare data for recommendation algorithms

        Args:
            sales_df: Sales transaction data
            products_df: Product information
            customers_df: Optional customer information
        """
        logger.info("Preparing data for recommendation engine")

        # Create user-item interaction matrix
        self.interaction_data = sales_df.groupby(['customer_id', 'product_id']).agg({
            'quantity': 'sum',
            'final_total': 'sum',
            'transaction_id': 'nunique'
        }).reset_index()

        self.interaction_data['rating'] = self._calculate_implicit_rating(self.interaction_data)

        # Create user-item matrix
        self.user_item_matrix = self.interaction_data.pivot_table(
            index='customer_id',
            columns='product_id',
            values='rating',
            fill_value=0
        )

        # Prepare product features
        self.product_features = self._prepare_product_features(products_df)

        # Prepare user profiles if customer data available
        if customers_df is not None:
            self.user_profiles = self._prepare_user_profiles(customers_df, sales_df)

        logger.info(f"Data prepared: {len(self.user_item_matrix)} users, {len(self.user_item_matrix.columns)} items")

    def _calculate_implicit_rating(self, interaction_df: pd.DataFrame) -> pd.Series:
        """
        Calculate implicit ratings from interaction data

        Uses a combination of quantity, spending, and frequency
        """
        # Normalize features
        quantity_norm = (interaction_df['quantity'] - interaction_df['quantity'].min()) / \
                        (interaction_df['quantity'].max() - interaction_df['quantity'].min())

        spending_norm = (interaction_df['final_total'] - interaction_df['final_total'].min()) / \
                        (interaction_df['final_total'].max() - interaction_df['final_total'].min())

        frequency_norm = (interaction_df['transaction_id'] - interaction_df['transaction_id'].min()) / \
                        (interaction_df['transaction_id'].max() - interaction_df['transaction_id'].min())

        # Weighted combination (scale 1-5)
        rating = 1 + 4 * (0.3 * quantity_norm + 0.4 * spending_norm + 0.3 * frequency_norm)

        return rating.fillna(1.0)

    def _prepare_product_features(self, products_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare product features for content-based filtering"""
        features_df = products_df.copy()

        # Create content description
        features_df['content'] = (
            features_df['product_name'].fillna('') + ' ' +
            features_df['category'].fillna('') + ' ' +
            features_df['brand'].fillna('') + ' ' +
            features_df['description'].fillna('')
        )

        # Numerical features
        numerical_features = ['unit_price', 'weight']
        for feature in numerical_features:
            if feature in features_df.columns:
                features_df[f'{feature}_scaled'] = self.scaler.fit_transform(
                    features_df[[feature]].fillna(features_df[feature].median())
                )

        # Categorical features (one-hot encoding)
        categorical_features = ['category', 'brand', 'seasonal']
        for feature in categorical_features:
            if feature in features_df.columns:
                dummies = pd.get_dummies(features_df[feature], prefix=feature)
                features_df = pd.concat([features_df, dummies], axis=1)

        self.item_profiles = features_df
        return features_df

    def _prepare_user_profiles(self, customers_df: pd.DataFrame,
                                sales_df: pd.DataFrame) -> pd.DataFrame:
        """Prepare user profiles from customer and transaction data"""
        # Basic customer features
        user_profiles = customers_df.copy()

        # Calculate user preferences from transaction history
        user_preferences = sales_df.groupby('customer_id').agg({
            'category': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else 'Unknown',
            'final_total': ['mean', 'sum', 'count'],
            'quantity': 'sum',
            'discount_rate': 'mean'
        }).reset_index()

        # Flatten column names
        user_preferences.columns = [
            'customer_id', 'preferred_category', 'avg_spending',
            'total_spending', 'transaction_count', 'total_quantity', 'avg_discount_usage'
        ]

        # Merge with customer data
        user_profiles = user_profiles.merge(user_preferences, on='customer_id', how='left')

        # Calculate user segments
        user_profiles['spending_segment'] = pd.qcut(
            user_profiles['total_spending'].fillna(0),
            q=3,
            labels=['Low', 'Medium', 'High']
        )

        user_profiles['frequency_segment'] = pd.qcut(
            user_profiles['transaction_count'].fillna(0),
            q=3,
            labels=['Infrequent', 'Regular', 'Frequent']
        )

        return user_profiles

    @log_performance()
    def train_collaborative_filtering(self) -> None:
        """Train collaborative filtering models"""
        logger.info("Training collaborative filtering models")

        if self.user_item_matrix is None:
            raise ValueError("User-item matrix not prepared. Run prepare_data first.")

        # Convert to sparse matrix for efficiency
        user_item_sparse = csr_matrix(self.user_item_matrix.values)

        # Calculate user similarity matrix
        logger.info("Calculating user similarity matrix...")
        user_similarity = cosine_similarity(user_item_sparse)
        self.user_similarity_matrix = pd.DataFrame(
            user_similarity,
            index=self.user_item_matrix.index,
            columns=self.user_item_matrix.index
        )

        # Calculate item similarity matrix
        logger.info("Calculating item similarity matrix...")
        item_similarity = cosine_similarity(user_item_sparse.T)
        self.item_similarity_matrix = pd.DataFrame(
            item_similarity,
            index=self.user_item_matrix.columns,
            columns=self.user_item_matrix.columns
        )

        logger.info("Collaborative filtering models trained successfully")

    @log_performance()
    def train_content_based_filtering(self) -> None:
        """Train content-based filtering model"""
        logger.info("Training content-based filtering model")

        if self.product_features is None:
            raise ValueError("Product features not prepared. Run prepare_data first.")

        # Create TF-IDF matrix from product content
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(
            self.product_features['content'].fillna('')
        )

        # Calculate content similarity matrix
        self.content_similarity_matrix = cosine_similarity(tfidf_matrix)
        self.content_similarity_matrix = pd.DataFrame(
            self.content_similarity_matrix,
            index=self.product_features['product_id'].values,
            columns=self.product_features['product_id'].values
        )

        logger.info("Content-based filtering model trained successfully")

    @log_performance()
    def train_matrix_factorization(self, n_components: int = 50) -> None:
        """Train matrix factorization model using SVD"""
        logger.info("Training matrix factorization model")

        if self.user_item_matrix is None:
            raise ValueError("User-item matrix not prepared. Run prepare_data first.")

        # Initialize and fit SVD
        self.svd_model = TruncatedSVD(
            n_components=min(n_components, min(self.user_item_matrix.shape) - 1),
            random_state=self.config.random_state
        )

        # Fit the model
        self.svd_model.fit(self.user_item_matrix.values)

        logger.info(f"Matrix factorization model trained with {self.svd_model.n_components} components")

    def train_all_models(self) -> None:
        """Train all recommendation models"""
        logger.info("Training all recommendation models")

        if self.method in ['collaborative', 'hybrid']:
            self.train_collaborative_filtering()

        if self.method in ['content', 'hybrid']:
            self.train_content_based_filtering()

        if self.method in ['matrix_factorization', 'hybrid']:
            self.train_matrix_factorization()

        logger.info("All models trained successfully")

    def get_collaborative_recommendations(self, user_id: str,
                                        n_recommendations: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Get recommendations using collaborative filtering

        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations

        Returns:
            List of (product_id, score) tuples
        """
        n_recommendations = n_recommendations or self.n_recommendations

        if user_id not in self.user_item_matrix.index:
            logger.warning(f"User {user_id} not found in training data")
            return self._get_popular_items(n_recommendations)

        # Get user's ratings
        user_ratings = self.user_item_matrix.loc[user_id]

        # Get similar users
        similar_users = self.user_similarity_matrix.loc[user_id].sort_values(ascending=False)[1:21]  # Top 20

        # Calculate weighted ratings
        recommendations = {}
        for similar_user_id, similarity in similar_users.items():
            if similarity <= 0:
                continue

            similar_user_ratings = self.user_item_matrix.loc[similar_user_id]

            for product_id, rating in similar_user_ratings.items():
                if rating > 0 and user_ratings[product_id] == 0:  # Item not rated by target user
                    if product_id not in recommendations:
                        recommendations[product_id] = 0
                    recommendations[product_id] += similarity * rating

        # Sort and return top N
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return sorted_recommendations[:n_recommendations]

    def get_content_based_recommendations(self, user_id: str,
                                        n_recommendations: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Get recommendations using content-based filtering

        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations

        Returns:
            List of (product_id, score) tuples
        """
        n_recommendations = n_recommendations or self.n_recommendations

        if user_id not in self.user_item_matrix.index:
            return self._get_popular_items(n_recommendations)

        # Get user's liked items
        user_ratings = self.user_item_matrix.loc[user_id]
        liked_items = user_ratings[user_ratings > 3].index.tolist()  # Items rated > 3

        if not liked_items:
            return self._get_popular_items(n_recommendations)

        # Calculate content-based scores
        recommendations = {}

        for liked_item in liked_items:
            if liked_item in self.content_similarity_matrix.index:
                similar_items = self.content_similarity_matrix.loc[liked_item].sort_values(ascending=False)[1:11]

                for similar_item, similarity in similar_items.items():
                    if user_ratings[similar_item] == 0:  # Not yet purchased
                        if similar_item not in recommendations:
                            recommendations[similar_item] = 0
                        recommendations[similar_item] += similarity * user_ratings[liked_item]

        # Sort and return top N
        sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return sorted_recommendations[:n_recommendations]

    def get_matrix_factorization_recommendations(self, user_id: str,
                                                n_recommendations: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Get recommendations using matrix factorization

        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations

        Returns:
            List of (product_id, score) tuples
        """
        n_recommendations = n_recommendations or self.n_recommendations

        if self.svd_model is None:
            raise ValueError("Matrix factorization model not trained")

        if user_id not in self.user_item_matrix.index:
            return self._get_popular_items(n_recommendations)

        # Get user index
        user_idx = self.user_item_matrix.index.get_loc(user_id)

        # Transform user-item matrix
        user_factors = self.svd_model.transform(self.user_item_matrix.values)
        item_factors = self.svd_model.components_

        # Calculate predicted ratings
        predicted_ratings = np.dot(user_factors[user_idx], item_factors)

        # Get user's actual ratings
        actual_ratings = self.user_item_matrix.iloc[user_idx].values

        # Create recommendations for unrated items
        recommendations = []
        for item_idx, (predicted_rating, actual_rating) in enumerate(zip(predicted_ratings, actual_ratings)):
            if actual_rating == 0:  # Unrated item
                product_id = self.user_item_matrix.columns[item_idx]
                recommendations.append((product_id, predicted_rating))

        # Sort and return top N
        recommendations.sort(key=lambda x: x[1], reverse=True)
        return recommendations[:n_recommendations]

    def get_hybrid_recommendations(self, user_id: str,
                                n_recommendations: Optional[int] = None,
                                weights: Optional[Dict[str, float]] = None) -> List[Tuple[str, float]]:
        """
        Get hybrid recommendations combining multiple methods

        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations
            weights: Weights for different methods

        Returns:
            List of (product_id, score) tuples
        """
        n_recommendations = n_recommendations or self.n_recommendations
        weights = weights or {'collaborative': 0.4, 'content': 0.3, 'matrix_factorization': 0.3}

        # Get recommendations from each method
        collaborative_recs = {}
        content_recs = {}
        mf_recs = {}

        try:
            if self.user_similarity_matrix is not None:
                collab_list = self.get_collaborative_recommendations(user_id, n_recommendations * 2)
                collaborative_recs = dict(collab_list)
        except Exception as e:
            logger.warning(f"Collaborative filtering failed: {e}")

        try:
            if self.content_similarity_matrix is not None:
                content_list = self.get_content_based_recommendations(user_id, n_recommendations * 2)
                content_recs = dict(content_list)
        except Exception as e:
            logger.warning(f"Content-based filtering failed: {e}")

        try:
            if self.svd_model is not None:
                mf_list = self.get_matrix_factorization_recommendations(user_id, n_recommendations * 2)
                mf_recs = dict(mf_list)
        except Exception as e:
            logger.warning(f"Matrix factorization failed: {e}")

        # Combine recommendations
        all_items = set(collaborative_recs.keys()) | set(content_recs.keys()) | set(mf_recs.keys())

        hybrid_scores = {}
        for item in all_items:
            score = 0
            if item in collaborative_recs:
                score += weights.get('collaborative', 0) * collaborative_recs[item]
            if item in content_recs:
                score += weights.get('content', 0) * content_recs[item]
            if item in mf_recs:
                score += weights.get('matrix_factorization', 0) * mf_recs[item]

            hybrid_scores[item] = score

        # Sort and return top N
        sorted_recommendations = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_recommendations[:n_recommendations]

    def get_recommendations(self, user_id: str,
                            n_recommendations: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Get recommendations using the configured method

        Args:
            user_id: User identifier
            n_recommendations: Number of recommendations

        Returns:
            List of (product_id, score) tuples
        """
        # Check cache first
        cache_key = f"{user_id}_{n_recommendations or self.n_recommendations}_{self.method}"
        if cache_key in self.recommendation_cache:
            return self.recommendation_cache[cache_key]

        # Generate recommendations based on method
        if self.method == 'collaborative':
            recommendations = self.get_collaborative_recommendations(user_id, n_recommendations)
        elif self.method == 'content':
            recommendations = self.get_content_based_recommendations(user_id, n_recommendations)
        elif self.method == 'matrix_factorization':
            recommendations = self.get_matrix_factorization_recommendations(user_id, n_recommendations)
        elif self.method == 'hybrid':
            recommendations = self.get_hybrid_recommendations(user_id, n_recommendations)
        else:
            raise ValueError(f"Unknown recommendation method: {self.method}")

        # Cache results
        self.recommendation_cache[cache_key] = recommendations

        return recommendations

    def _get_popular_items(self, n_recommendations: int) -> List[Tuple[str, float]]:
        """Get popular items as fallback for cold start problem"""
        if self.user_item_matrix is None:
            return []

        # Calculate item popularity (sum of ratings)
        item_popularity = self.user_item_matrix.sum(axis=0).sort_values(ascending=False)

        popular_items = []
        for product_id, popularity_score in item_popularity.head(n_recommendations).items():
            popular_items.append((product_id, float(popularity_score)))

        return popular_items

    def get_similar_items(self, product_id: str, n_similar: int = 10) -> List[Tuple[str, float]]:
        """
        Get items similar to a given product

        Args:
            product_id: Product identifier
            n_similar: Number of similar items to return

        Returns:
            List of (product_id, similarity_score) tuples
        """
        if self.content_similarity_matrix is None:
            logger.warning("Content similarity matrix not available")
            return []

        if product_id not in self.content_similarity_matrix.index:
            logger.warning(f"Product {product_id} not found in similarity matrix")
            return []

        similar_items = self.content_similarity_matrix.loc[product_id].sort_values(ascending=False)[1:n_similar+1]

        return [(item_id, float(similarity)) for item_id, similarity in similar_items.items()]

    def evaluate_recommendations(self, test_interactions: pd.DataFrame,
                                n_recommendations: int = 10) -> Dict[str, float]:
        """
        Evaluate recommendation performance

        Args:
            test_interactions: Test interaction data
            n_recommendations: Number of recommendations to evaluate

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating recommendation performance")

        # Prepare test data
        test_users = test_interactions['customer_id'].unique()

        precision_scores = []
        recall_scores = []

        for user_id in test_users[:100]:  # Evaluate on first 100 users for efficiency
            # Get recommendations
            recommendations = self.get_recommendations(user_id, n_recommendations)
            recommended_items = [item_id for item_id, _ in recommendations]

            # Get actual items the user interacted with in test set
            actual_items = test_interactions[
                test_interactions['customer_id'] == user_id
            ]['product_id'].tolist()

            if not actual_items:
                continue

            # Calculate precision and recall
            relevant_recommended = set(recommended_items) & set(actual_items)

            precision = len(relevant_recommended) / len(recommended_items) if recommended_items else 0
            recall = len(relevant_recommended) / len(actual_items) if actual_items else 0

            precision_scores.append(precision)
            recall_scores.append(recall)

        # Calculate average metrics
        avg_precision = np.mean(precision_scores) if precision_scores else 0
        avg_recall = np.mean(recall_scores) if recall_scores else 0
        f1_score = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall) if (avg_precision + avg_recall) > 0 else 0

        metrics = {
            'precision': avg_precision,
            'recall': avg_recall,
            'f1_score': f1_score,
            'evaluated_users': len(precision_scores)
        }

        logger.info(f"Evaluation completed: Precision={avg_precision:.3f}, Recall={avg_recall:.3f}, F1={f1_score:.3f}")

        return metrics

    def save_model(self, filepath: str):
        """Save trained recommendation models"""
        model_data = {
            'method': self.method,
            'n_recommendations': self.n_recommendations,
            'user_similarity_matrix': self.user_similarity_matrix,
            'item_similarity_matrix': self.item_similarity_matrix,
            'content_similarity_matrix': self.content_similarity_matrix,
            'svd_model': self.svd_model,
            'scaler': self.scaler,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'user_item_matrix': self.user_item_matrix,
            'product_features': self.product_features,
            'user_profiles': self.user_profiles,
            'item_profiles': self.item_profiles
        }

        joblib.dump(model_data, filepath)
        logger.info(f"Recommendation models saved to {filepath}")

    def load_model(self, filepath: str):
        """Load trained recommendation models"""
        model_data = joblib.load(filepath)

        self.method = model_data['method']
        self.n_recommendations = model_data['n_recommendations']
        self.user_similarity_matrix = model_data['user_similarity_matrix']
        self.item_similarity_matrix = model_data['item_similarity_matrix']
        self.content_similarity_matrix = model_data['content_similarity_matrix']
        self.svd_model = model_data['svd_model']
        self.scaler = model_data['scaler']
        self.tfidf_vectorizer = model_data['tfidf_vectorizer']
        self.user_item_matrix = model_data['user_item_matrix']
        self.product_features = model_data['product_features']
        self.user_profiles = model_data['user_profiles']
        self.item_profiles = model_data['item_profiles']

        logger.info(f"Recommendation models loaded from {filepath}")


# Convenience function for quick recommendations
def get_product_recommendations(sales_df: pd.DataFrame, products_df: pd.DataFrame,
                                user_id: str, n_recommendations: int = 10,
                                method: str = 'hybrid') -> List[Tuple[str, float]]:
    """
    Quick function to get product recommendations

    Args:
        sales_df: Sales transaction data
        products_df: Product information
        user_id: User identifier
        n_recommendations: Number of recommendations
        method: Recommendation method

    Returns:
        List of (product_id, score) tuples
    """
    engine = RecommendationEngine(method=method, n_recommendations=n_recommendations)
    engine.prepare_data(sales_df, products_df)
    engine.train_all_models()

    return engine.get_recommendations(user_id, n_recommendations)
