"""
External API Integration Manager for Smart Retail Analytics Platform
Manages connections to external services and data sources
"""

import requests
import asyncio
import aiohttp
from typing import Dict, List, Optional, Any, Union, Callable
from datetime import datetime, timedelta
import json
import pandas as pd
from pathlib import Path
import time
import hashlib

from ..utils.logger import get_logger
from ..utils.config_loader import get_config

logger = get_logger(__name__)


class APIConnector:
    """Base class for API connections"""

    def __init__(self, base_url: str, api_key: str = None,
                rate_limit: int = 100, timeout: int = 30):
        """
        Initialize API connector

        Args:
            base_url: Base URL for the API
            api_key: API authentication key
            rate_limit: Requests per minute limit
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.rate_limit = rate_limit
        self.timeout = timeout

        # Rate limiting
        self.last_request_time = 0
        self.request_count = 0
        self.rate_window_start = time.time()

        # Session for connection pooling
        self.session = requests.Session()

        # Setup default headers
        self._setup_headers()

    def _setup_headers(self):
        """Setup default headers"""
        self.session.headers.update({
            'User-Agent': 'Smart-Retail-Analytics/1.4.0',
            'Accept': 'application/json',
            'Content-Type': 'application/json'
        })

        if self.api_key:
            self.session.headers.update({
                'Authorization': f'Bearer {self.api_key}'
            })

    def _check_rate_limit(self):
        """Check and enforce rate limiting"""
        current_time = time.time()

        # Reset counter if window has passed
        if current_time - self.rate_window_start >= 60:
            self.request_count = 0
            self.rate_window_start = current_time

        # Check if we've exceeded rate limit
        if self.request_count >= self.rate_limit:
            sleep_time = 60 - (current_time - self.rate_window_start)
            if sleep_time > 0:
                logger.warning(f"Rate limit reached, sleeping for {sleep_time:.1f}s")
                time.sleep(sleep_time)
                self.request_count = 0
                self.rate_window_start = time.time()

        self.request_count += 1

    def make_request(self, method: str, endpoint: str,
                    params: Optional[Dict] = None,
                    data: Optional[Dict] = None,
                    headers: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Make HTTP request with rate limiting and error handling

        Args:
            method: HTTP method
            endpoint: API endpoint
            params: Query parameters
            data: Request body data
            headers: Additional headers

        Returns:
            Response data
        """
        try:
            self._check_rate_limit()

            url = f"{self.base_url}/{endpoint.lstrip('/')}"

            # Merge headers
            request_headers = self.session.headers.copy()
            if headers:
                request_headers.update(headers)

            response = self.session.request(
                method=method.upper(),
                url=url,
                params=params,
                json=data,
                headers=request_headers,
                timeout=self.timeout
            )

            response.raise_for_status()

            return response.json() if response.content else {}

        except requests.exceptions.RequestException as e:
            logger.error(f"API request failed: {e}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON response: {e}")
            raise

    def get(self, endpoint: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        """Make GET request"""
        return self.make_request('GET', endpoint, params=params)

    def post(self, endpoint: str, data: Optional[Dict] = None) -> Dict[str, Any]:
        """Make POST request"""
        return self.make_request('POST', endpoint, data=data)

    def put(self, endpoint: str, data: Optional[Dict] = None) -> Dict[str, Any]:
        """Make PUT request"""
        return self.make_request('PUT', endpoint, data=data)

    def delete(self, endpoint: str) -> Dict[str, Any]:
        """Make DELETE request"""
        return self.make_request('DELETE', endpoint)


class ExternalAPIManager:
    """
    Manager for multiple external API integrations

    Features:
    - Multiple API connector management
    - Data synchronization
    - Caching and error handling
    - Webhook processing
    """

    def __init__(self):
        """Initialize external API manager"""
        self.config = get_config()
        self.connectors = {}
        self.data_cache = {}
        self.cache_ttl = 300  # 5 minutes default

        # Setup connectors from config
        self._setup_connectors()

        logger.info("External API manager initialized")

    def _setup_connectors(self):
        """Setup API connectors from configuration"""
        try:
            # Weather API (OpenWeatherMap example)
            weather_config = getattr(self.config, 'weather_api', None)
            if weather_config:
                self.add_connector('weather', APIConnector(
                    base_url='https://api.openweathermap.org/data/2.5',
                    api_key=getattr(weather_config, 'api_key', None),
                    rate_limit=60
                ))

            # Economic indicators API
            economic_config = getattr(self.config, 'economic_api', None)
            if economic_config:
                self.add_connector('economic', APIConnector(
                    base_url='https://api.stlouisfed.org/fred/series',
                    api_key=getattr(economic_config, 'api_key', None),
                    rate_limit=120
                ))

            # Social media APIs would be added here
            # Google Analytics, Facebook, Twitter, etc.

        except Exception as e:
            logger.warning(f"Some API connectors could not be initialized: {e}")

    def add_connector(self, name: str, connector: APIConnector):
        """Add API connector"""
        self.connectors[name] = connector
        logger.info(f"Added API connector: {name}")

    def get_connector(self, name: str) -> Optional[APIConnector]:
        """Get API connector by name"""
        return self.connectors.get(name)

    def _get_cache_key(self, connector_name: str, endpoint: str,
                        params: Optional[Dict] = None) -> str:
        """Generate cache key for request"""
        key_data = f"{connector_name}_{endpoint}_{json.dumps(params or {}, sort_keys=True)}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def _is_cache_valid(self, cache_entry: Dict) -> bool:
        """Check if cache entry is still valid"""
        return (datetime.now() - cache_entry['timestamp']).seconds < self.cache_ttl

    def fetch_data(self, connector_name: str, endpoint: str,
                    params: Optional[Dict] = None, use_cache: bool = True) -> Dict[str, Any]:
        """
        Fetch data from external API with caching

        Args:
            connector_name: Name of the API connector
            endpoint: API endpoint
            params: Query parameters
            use_cache: Whether to use caching

        Returns:
            API response data
        """
        try:
            # Check cache first
            if use_cache:
                cache_key = self._get_cache_key(connector_name, endpoint, params)
                if cache_key in self.data_cache:
                    cache_entry = self.data_cache[cache_key]
                    if self._is_cache_valid(cache_entry):
                        logger.debug(f"Using cached data for {connector_name}/{endpoint}")
                        return cache_entry['data']

            # Get connector
            connector = self.get_connector(connector_name)
            if not connector:
                raise ValueError(f"Connector not found: {connector_name}")

            # Fetch data
            data = connector.get(endpoint, params)

            # Cache the result
            if use_cache:
                cache_key = self._get_cache_key(connector_name, endpoint, params)
                self.data_cache[cache_key] = {
                    'data': data,
                    'timestamp': datetime.now()
                }

            return data

        except Exception as e:
            logger.error(f"Failed to fetch data from {connector_name}: {e}")
            raise

    def get_weather_data(self, city: str, country_code: str = 'US') -> Optional[Dict[str, Any]]:
        """
        Get weather data for a city

        Args:
            city: City name
            country_code: Country code (ISO 3166)

        Returns:
            Weather data or None if failed
        """
        try:
            params = {
                'q': f"{city},{country_code}",
                'appid': self.connectors['weather'].api_key,
                'units': 'metric'
            }

            weather_data = self.fetch_data('weather', 'weather', params)

            # Extract relevant information
            return {
                'city': weather_data.get('name'),
                'country': weather_data.get('sys', {}).get('country'),
                'temperature': weather_data.get('main', {}).get('temp'),
                'humidity': weather_data.get('main', {}).get('humidity'),
                'pressure': weather_data.get('main', {}).get('pressure'),
                'weather': weather_data.get('weather', [{}])[0].get('main'),
                'description': weather_data.get('weather', [{}])[0].get('description'),
                'timestamp': datetime.now()
            }

        except Exception as e:
            logger.error(f"Failed to get weather data: {e}")
            return None

    def get_economic_indicators(self, indicators: List[str],
                                start_date: Optional[datetime] = None,
                                end_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Get economic indicators data

        Args:
            indicators: List of economic indicator series IDs
            start_date: Start date for data
            end_date: End date for data

        Returns:
            DataFrame with economic indicators
        """
        try:
            if 'economic' not in self.connectors:
                logger.warning("Economic API connector not available")
                return pd.DataFrame()

            # Default date range
            if not end_date:
                end_date = datetime.now()
            if not start_date:
                start_date = end_date - timedelta(days=365)

            all_data = []

            for indicator in indicators:
                try:
                    params = {
                        'series_id': indicator,
                        'api_key': self.connectors['economic'].api_key,
                        'file_type': 'json',
                        'observation_start': start_date.strftime('%Y-%m-%d'),
                        'observation_end': end_date.strftime('%Y-%m-%d')
                    }

                    data = self.fetch_data('economic', 'observations', params)

                    # Process observations
                    observations = data.get('observations', [])
                    for obs in observations:
                        all_data.append({
                            'indicator': indicator,
                            'date': pd.to_datetime(obs.get('date')),
                            'value': float(obs.get('value', 0)) if obs.get('value', '.') != '.' else None
                        })

                except Exception as e:
                    logger.error(f"Failed to get data for indicator {indicator}: {e}")

            if all_data:
                df = pd.DataFrame(all_data)
                # Pivot to have indicators as columns
                df_pivot = df.pivot(index='date', columns='indicator', values='value')
                return df_pivot.fillna(method='ffill')

            return pd.DataFrame()

        except Exception as e:
            logger.error(f"Failed to get economic indicators: {e}")
            return pd.DataFrame()

    def sync_external_data(self, store_locations: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        Synchronize external data for all store locations

        Args:
            store_locations: List of store location info (city, state, country)

        Returns:
            Synchronized external data
        """
        try:
            external_data = {
                'weather': {},
                'economic': {},
                'sync_timestamp': datetime.now()
            }

            # Get weather data for each store location
            for store in store_locations:
                store_id = store.get('store_id')
                city = store.get('city')
                country = store.get('country_code', 'US')

                if city:
                    weather_data = self.get_weather_data(city, country)
                    if weather_data:
                        external_data['weather'][store_id] = weather_data

            # Get economic indicators
            economic_indicators = ['UNRATE', 'CPIAUCSL', 'GDPC1']  # Unemployment, CPI, GDP
            economic_data = self.get_economic_indicators(economic_indicators)
            if not economic_data.empty:
                # Get latest values
                latest_data = economic_data.iloc[-1].to_dict()
                external_data['economic'] = {
                    'unemployment_rate': latest_data.get('UNRATE'),
                    'consumer_price_index': latest_data.get('CPIAUCSL'),
                    'gdp': latest_data.get('GDPC1'),
                    'date': economic_data.index[-1]
                }

            logger.info(f"External data synchronized for {len(store_locations)} locations")
            return external_data

        except Exception as e:
            logger.error(f"Failed to sync external data: {e}")
            return {'error': str(e)}

    def process_webhook(self, source: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process incoming webhook data

        Args:
            source: Webhook source identifier
            data: Webhook payload data

        Returns:
            Processing result
        """
        try:
            logger.info(f"Processing webhook from {source}")

            # Route webhook based on source
            if source == 'pos_system':
                return self._process_pos_webhook(data)
            elif source == 'inventory_system':
                return self._process_inventory_webhook(data)
            elif source == 'customer_service':
                return self._process_customer_service_webhook(data)
            else:
                logger.warning(f"Unknown webhook source: {source}")
                return {'status': 'unknown_source', 'message': f'Unknown source: {source}'}

        except Exception as e:
            logger.error(f"Webhook processing failed: {e}")
            return {'status': 'error', 'message': str(e)}

    def _process_pos_webhook(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process POS system webhook"""
        # Extract transaction data and trigger real-time analytics
        transaction_data = data.get('transaction', {})

        # You would typically:
        # 1. Validate the transaction data
        # 2. Store in database
        # 3. Trigger real-time ML predictions
        # 4. Update dashboards

        logger.info(f"Processed POS transaction: {transaction_data.get('transaction_id')}")
        return {'status': 'processed', 'transaction_id': transaction_data.get('transaction_id')}

    def _process_inventory_webhook(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process inventory system webhook"""
        inventory_update = data.get('inventory_update', {})

        # Process inventory changes and trigger reorder alerts if needed

        logger.info(f"Processed inventory update for product: {inventory_update.get('product_id')}")
        return {'status': 'processed', 'product_id': inventory_update.get('product_id')}

    def _process_customer_service_webhook(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process customer service webhook"""
        service_data = data.get('service_request', {})

        # Process customer service interactions for sentiment analysis

        logger.info(f"Processed service request: {service_data.get('request_id')}")
        return {'status': 'processed', 'request_id': service_data.get('request_id')}

    def clear_cache(self):
        """Clear data cache"""
        self.data_cache.clear()
        logger.info("External API cache cleared")

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            'total_entries': len(self.data_cache),
            'cache_ttl': self.cache_ttl,
            'oldest_entry': min([entry['timestamp'] for entry in self.data_cache.values()]) if self.data_cache else None,
            'newest_entry': max([entry['timestamp'] for entry in self.data_cache.values()]) if self.data_cache else None
        }


# Convenience functions
def get_external_data_manager() -> ExternalAPIManager:
    """Get external API manager instance"""
    return ExternalAPIManager()

def sync_store_weather_data(store_locations: List[Dict[str, str]]) -> Dict[str, Any]:
    """Quick function to sync weather data for all stores"""
    manager = ExternalAPIManager()
    return manager.sync_external_data(store_locations)

def process_external_webhook(source: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Quick function to process external webhook"""
    manager = ExternalAPIManager()
    return manager.process_webhook(source, data)
