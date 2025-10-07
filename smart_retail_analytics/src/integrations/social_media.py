"""
Social Media Integration for Smart Retail Analytics Platform
Sentiment analysis and social media monitoring for brand insights
"""

import requests
import pandas as pd
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
import json
import re
from textblob import TextBlob

from ..utils.logger import get_logger
from ..utils.config_loader import get_config
from .external_apis import APIConnector

logger = get_logger(__name__)


class SocialMediaConnector:
    """
    Social media integration for brand monitoring and sentiment analysis

    Features:
    - Multi-platform data collection (Twitter, Facebook, Instagram)
    - Sentiment analysis and brand monitoring
    - Trend analysis and hashtag tracking
    - Social media ROI calculation
    """

    def __init__(self):
        """Initialize social media connector"""
        self.config = get_config()
        self.connectors = {}
        self.sentiment_cache = {}

        # Setup API connectors
        self._setup_connectors()

        logger.info("Social media connector initialized")

    def _setup_connectors(self):
        """Setup social media API connectors"""
        try:
            # Twitter API v2 (requires bearer token)
            twitter_config = getattr(self.config, 'twitter_api', None)
            if twitter_config and hasattr(twitter_config, 'bearer_token'):
                self.connectors['twitter'] = APIConnector(
                    base_url='https://api.twitter.com/2',
                    api_key=twitter_config.bearer_token,
                    rate_limit=300  # Twitter API v2 rate limit
                )

            # Facebook/Instagram Graph API
            facebook_config = getattr(self.config, 'facebook_api', None)
            if facebook_config and hasattr(facebook_config, 'access_token'):
                self.connectors['facebook'] = APIConnector(
                    base_url='https://graph.facebook.com/v18.0',
                    api_key=facebook_config.access_token,
                    rate_limit=200
                )

            # YouTube Data API
            youtube_config = getattr(self.config, 'youtube_api', None)
            if youtube_config and hasattr(youtube_config, 'api_key'):
                self.connectors['youtube'] = APIConnector(
                    base_url='https://www.googleapis.com/youtube/v3',
                    api_key=youtube_config.api_key,
                    rate_limit=100
                )

        except Exception as e:
            logger.warning(f"Some social media connectors could not be initialized: {e}")

    def search_twitter_mentions(self, brand_keywords: List[str],
                                max_results: int = 100,
                                days_back: int = 7) -> pd.DataFrame:
        """
        Search Twitter mentions for brand keywords

        Args:
            brand_keywords: List of keywords to search for
            max_results: Maximum number of tweets to retrieve
            days_back: How many days back to search

        Returns:
            DataFrame with tweet data and sentiment analysis
        """
        try:
            if 'twitter' not in self.connectors:
                logger.warning("Twitter API not configured")
                return pd.DataFrame()

            # Build search query
            query = ' OR '.join([f'"{keyword}"' for keyword in brand_keywords])

            # Calculate date range
            start_time = (datetime.now() - timedelta(days=days_back)).isoformat()

            # Search parameters
            params = {
                'query': query,
                'max_results': min(max_results, 100),  # Twitter API limit
                'start_time': start_time,
                'tweet.fields': 'created_at,author_id,public_metrics,context_annotations,lang',
                'user.fields': 'name,username,verified,public_metrics',
                'expansions': 'author_id'
            }

            # Make API request
            response = self.connectors['twitter'].get('tweets/search/recent', params)

            # Process response
            tweets_data = []
            tweets = response.get('data', [])
            users = {user['id']: user for user in response.get('includes', {}).get('users', [])}

            for tweet in tweets:
                user = users.get(tweet['author_id'], {})

                # Perform sentiment analysis
                sentiment = self._analyze_sentiment(tweet['text'])

                tweets_data.append({
                    'tweet_id': tweet['id'],
                    'text': tweet['text'],
                    'created_at': pd.to_datetime(tweet['created_at']),
                    'author_id': tweet['author_id'],
                    'author_name': user.get('name', ''),
                    'author_username': user.get('username', ''),
                    'author_verified': user.get('verified', False),
                    'author_followers': user.get('public_metrics', {}).get('followers_count', 0),
                    'retweet_count': tweet.get('public_metrics', {}).get('retweet_count', 0),
                    'like_count': tweet.get('public_metrics', {}).get('like_count', 0),
                    'reply_count': tweet.get('public_metrics', {}).get('reply_count', 0),
                    'quote_count': tweet.get('public_metrics', {}).get('quote_count', 0),
                    'language': tweet.get('lang', ''),
                    'sentiment_polarity': sentiment['polarity'],
                    'sentiment_subjectivity': sentiment['subjectivity'],
                    'sentiment_label': sentiment['label'],
                    'engagement_score': self._calculate_engagement_score(tweet.get('public_metrics', {}))
                })

            df = pd.DataFrame(tweets_data)
            logger.info(f"Retrieved {len(df)} Twitter mentions")

            return df

        except Exception as e:
            logger.error(f"Failed to search Twitter mentions: {e}")
            return pd.DataFrame()

    def get_facebook_page_insights(self, page_id: str,
                                    metrics: List[str] = None,
                                    days_back: int = 30) -> Dict[str, Any]:
        """
        Get Facebook page insights and metrics

        Args:
            page_id: Facebook page ID
            metrics: List of metrics to retrieve
            days_back: Number of days of data to retrieve

        Returns:
            Dictionary with page insights
        """
        try:
            if 'facebook' not in self.connectors:
                logger.warning("Facebook API not configured")
                return {}

            if not metrics:
                metrics = [
                    'page_fan_adds',
                    'page_fan_removes',
                    'page_views',
                    'page_post_engagements',
                    'page_impressions',
                    'page_reach'
                ]

            # Calculate date range
            since = (datetime.now() - timedelta(days=days_back)).strftime('%Y-%m-%d')
            until = datetime.now().strftime('%Y-%m-%d')

            insights = {}

            # Get page insights
            for metric in metrics:
                try:
                    params = {
                        'metric': metric,
                        'since': since,
                        'until': until,
                        'period': 'day'
                    }

                    response = self.connectors['facebook'].get(
                        f'{page_id}/insights',
                        params
                    )

                    insights[metric] = response.get('data', [])

                except Exception as e:
                    logger.warning(f"Failed to get metric {metric}: {e}")

            # Get page posts
            posts_params = {
                'fields': 'message,created_time,likes.summary(true),comments.summary(true),shares',
                'limit': 50
            }

            posts_response = self.connectors['facebook'].get(
                f'{page_id}/posts',
                posts_params
            )

            posts_data = []
            for post in posts_response.get('data', []):
                if 'message' in post:
                    sentiment = self._analyze_sentiment(post['message'])

                    posts_data.append({
                        'post_id': post['id'],
                        'message': post['message'],
                        'created_time': pd.to_datetime(post['created_time']),
                        'likes_count': post.get('likes', {}).get('summary', {}).get('total_count', 0),
                        'comments_count': post.get('comments', {}).get('summary', {}).get('total_count', 0),
                        'shares_count': post.get('shares', {}).get('count', 0),
                        'sentiment_polarity': sentiment['polarity'],
                        'sentiment_label': sentiment['label']
                    })

            insights['posts'] = posts_data

            logger.info(f"Retrieved Facebook insights for page {page_id}")
            return insights

        except Exception as e:
            logger.error(f"Failed to get Facebook insights: {e}")
            return {}

    def analyze_brand_sentiment(self, mentions_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze overall brand sentiment from social media mentions

        Args:
            mentions_df: DataFrame with social media mentions

        Returns:
            Sentiment analysis summary
        """
        try:
            if mentions_df.empty:
                return {'error': 'No data provided'}

            # Overall sentiment distribution
            sentiment_counts = mentions_df['sentiment_label'].value_counts()
            total_mentions = len(mentions_df)

            sentiment_summary = {
                'total_mentions': total_mentions,
                'positive_mentions': int(sentiment_counts.get('positive', 0)),
                'negative_mentions': int(sentiment_counts.get('negative', 0)),
                'neutral_mentions': int(sentiment_counts.get('neutral', 0)),
                'positive_percentage': float(sentiment_counts.get('positive', 0) / total_mentions * 100),
                'negative_percentage': float(sentiment_counts.get('negative', 0) / total_mentions * 100),
                'neutral_percentage': float(sentiment_counts.get('neutral', 0) / total_mentions * 100),
                'average_sentiment': float(mentions_df['sentiment_polarity'].mean()),
                'sentiment_volatility': float(mentions_df['sentiment_polarity'].std())
            }

            # Time-based sentiment trends
            if 'created_at' in mentions_df.columns:
                daily_sentiment = mentions_df.groupby(
                    mentions_df['created_at'].dt.date
                ).agg({
                    'sentiment_polarity': ['mean', 'count'],
                    'sentiment_label': lambda x: (x == 'positive').sum()
                }).reset_index()

                daily_sentiment.columns = ['date', 'avg_sentiment', 'mention_count', 'positive_count']
                sentiment_summary['daily_trends'] = daily_sentiment.to_dict('records')

            # Top engaging content
            if 'engagement_score' in mentions_df.columns:
                top_engaging = mentions_df.nlargest(10, 'engagement_score')[
                    ['text', 'engagement_score', 'sentiment_label']
                ].to_dict('records')
                sentiment_summary['top_engaging_content'] = top_engaging

            # Most negative mentions (for crisis monitoring)
            most_negative = mentions_df.nsmallest(5, 'sentiment_polarity')[
                ['text', 'sentiment_polarity', 'created_at']
            ].to_dict('records')
            sentiment_summary['most_negative_mentions'] = most_negative

            return sentiment_summary

        except Exception as e:
            logger.error(f"Failed to analyze brand sentiment: {e}")
            return {'error': str(e)}

    def track_hashtag_performance(self, hashtags: List[str],
                                days_back: int = 7) -> pd.DataFrame:
        """
        Track hashtag performance and trends

        Args:
            hashtags: List of hashtags to track
            days_back: Number of days to analyze

        Returns:
            DataFrame with hashtag performance metrics
        """
        try:
            hashtag_data = []

            for hashtag in hashtags:
                # Search for hashtag mentions
                search_query = f"#{hashtag}"
                mentions_df = self.search_twitter_mentions([search_query], max_results=100, days_back=days_back)

                if not mentions_df.empty:
                    # Calculate hashtag metrics
                    total_mentions = len(mentions_df)
                    total_engagement = mentions_df['engagement_score'].sum()
                    avg_sentiment = mentions_df['sentiment_polarity'].mean()
                    reach = mentions_df['author_followers'].sum()

                    # Daily trends
                    daily_counts = mentions_df.groupby(
                        mentions_df['created_at'].dt.date
                    ).size().to_dict()

                    hashtag_data.append({
                        'hashtag': hashtag,
                        'total_mentions': total_mentions,
                        'total_engagement': total_engagement,
                        'avg_engagement_per_mention': total_engagement / total_mentions if total_mentions > 0 else 0,
                        'avg_sentiment': avg_sentiment,
                        'total_reach': reach,
                        'sentiment_label': 'positive' if avg_sentiment > 0.1 else 'negative' if avg_sentiment < -0.1 else 'neutral',
                        'daily_trends': daily_counts,
                        'peak_day': max(daily_counts, key=daily_counts.get) if daily_counts else None,
                        'peak_mentions': max(daily_counts.values()) if daily_counts else 0
                    })

            df = pd.DataFrame(hashtag_data)
            logger.info(f"Tracked performance for {len(hashtags)} hashtags")

            return df

        except Exception as e:
            logger.error(f"Failed to track hashtag performance: {e}")
            return pd.DataFrame()

    def _analyze_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Analyze sentiment of text using TextBlob

        Args:
            text: Text to analyze

        Returns:
            Sentiment analysis results
        """
        try:
            # Check cache first
            text_hash = hash(text)
            if text_hash in self.sentiment_cache:
                return self.sentiment_cache[text_hash]

            # Clean text
            cleaned_text = self._clean_text(text)

            # Analyze sentiment
            blob = TextBlob(cleaned_text)
            polarity = blob.sentiment.polarity  # -1 to 1
            subjectivity = blob.sentiment.subjectivity  # 0 to 1

            # Classify sentiment
            if polarity > 0.1:
                label = 'positive'
            elif polarity < -0.1:
                label = 'negative'
            else:
                label = 'neutral'

            result = {
                'polarity': polarity,
                'subjectivity': subjectivity,
                'label': label
            }

            # Cache result
            self.sentiment_cache[text_hash] = result

            return result

        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            return {'polarity': 0.0, 'subjectivity': 0.0, 'label': 'neutral'}

    def _clean_text(self, text: str) -> str:
        """Clean text for sentiment analysis"""
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove user mentions and hashtags for cleaner analysis
        text = re.sub(r'@\w+|#\w+', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text.strip()

    def _calculate_engagement_score(self, metrics: Dict[str, int]) -> float:
        """Calculate engagement score from social media metrics"""
        likes = metrics.get('like_count', 0)
        retweets = metrics.get('retweet_count', 0)
        replies = metrics.get('reply_count', 0)
        quotes = metrics.get('quote_count', 0)

        # Weighted engagement score
        score = (likes * 1) + (retweets * 2) + (replies * 1.5) + (quotes * 1.5)
        return float(score)

    def generate_social_media_report(self, brand_keywords: List[str],
                                    days_back: int = 30) -> Dict[str, Any]:
        """
        Generate comprehensive social media monitoring report

        Args:
            brand_keywords: Brand keywords to monitor
            days_back: Analysis period in days

        Returns:
            Comprehensive social media report
        """
        try:
            report = {
                'report_date': datetime.now().isoformat(),
                'analysis_period_days': days_back,
                'brand_keywords': brand_keywords
            }

            # Get Twitter mentions
            twitter_mentions = self.search_twitter_mentions(brand_keywords, max_results=500, days_back=days_back)

            if not twitter_mentions.empty:
                # Sentiment analysis
                sentiment_analysis = self.analyze_brand_sentiment(twitter_mentions)
                report['sentiment_analysis'] = sentiment_analysis

                # Top influencers
                top_influencers = twitter_mentions.nlargest(10, 'author_followers')[
                    ['author_name', 'author_username', 'author_followers', 'text', 'engagement_score']
                ].to_dict('records')
                report['top_influencers'] = top_influencers

                # Most viral content
                viral_content = twitter_mentions.nlargest(10, 'engagement_score')[
                    ['text', 'engagement_score', 'sentiment_label', 'created_at']
                ].to_dict('records')
                report['viral_content'] = viral_content

                # Language distribution
                language_dist = twitter_mentions['language'].value_counts().head(5).to_dict()
                report['language_distribution'] = language_dist
            else:
                report['message'] = 'No Twitter mentions found for the specified keywords'

            # Hashtag tracking (extract from brand keywords)
            hashtags = [kw for kw in brand_keywords if kw.startswith('#')]
            if hashtags:
                hashtag_performance = self.track_hashtag_performance(
                    [h.replace('#', '') for h in hashtags],
                    days_back
                )
                if not hashtag_performance.empty:
                    report['hashtag_performance'] = hashtag_performance.to_dict('records')

            # Recommendations based on analysis
            report['recommendations'] = self._generate_social_media_recommendations(report)

            logger.info(f"Generated social media report for {len(brand_keywords)} keywords")
            return report

        except Exception as e:
            logger.error(f"Failed to generate social media report: {e}")
            return {'error': str(e)}

    def _generate_social_media_recommendations(self, report: Dict[str, Any]) -> List[str]:
        """Generate actionable recommendations based on social media analysis"""
        recommendations = []

        sentiment_data = report.get('sentiment_analysis', {})

        # Sentiment-based recommendations
        if sentiment_data.get('negative_percentage', 0) > 20:
            recommendations.append("High negative sentiment detected. Consider crisis management strategy.")
            recommendations.append("Engage directly with negative mentions to address concerns.")

        if sentiment_data.get('positive_percentage', 0) > 60:
            recommendations.append("Strong positive sentiment. Amplify positive content and testimonials.")

        # Engagement recommendations
        if 'viral_content' in report:
            recommendations.append("Analyze viral content patterns to improve content strategy.")

        if 'top_influencers' in report:
            recommendations.append("Consider partnerships with top influencers for brand amplification.")

        # Content recommendations
        if sentiment_data.get('total_mentions', 0) < 50:
            recommendations.append("Low brand mention volume. Increase social media presence and engagement.")

        return recommendations[:5]  # Return top 5 recommendations


# Convenience functions
def monitor_brand_sentiment(brand_keywords: List[str], days_back: int = 7) -> Dict[str, Any]:
    """Quick function to monitor brand sentiment"""
    connector = SocialMediaConnector()
    mentions = connector.search_twitter_mentions(brand_keywords, max_results=200, days_back=days_back)

    if not mentions.empty:
        return connector.analyze_brand_sentiment(mentions)
    else:
        return {'message': 'No mentions found'}

def generate_social_report(brand_keywords: List[str], days_back: int = 30) -> Dict[str, Any]:
    """Quick function to generate comprehensive social media report"""
    connector = SocialMediaConnector()
    return connector.generate_social_media_report(brand_keywords, days_back)
