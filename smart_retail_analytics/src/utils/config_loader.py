"""
Configuration loader for Smart Retail Analytics Platform
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv
import string
from dataclasses import dataclass, field

from .logger import get_logger

logger = get_logger(__name__)


class ConfigLoader:
    """Configuration management for the Smart Retail Analytics Platform"""
    
    def __init__(self, config_path: Optional[str] = None, env_path: Optional[str] = None):
        """
        Initialize configuration loader
        
        Args:
            config_path: Path to YAML config file
            env_path: Path to .env file
        """
        self.project_root = self._get_project_root()
        
        # Default paths
        self.config_path = config_path or self.project_root / "config" / "config.yaml"
        self.env_path = env_path or self.project_root / ".env"
        
        # Load environment variables
        self._load_environment()
        
        # Load configuration
        self._config = self._load_config()
        
        logger.info(f"Configuration loaded from {self.config_path}")
    
    def _get_project_root(self) -> Path:
        """Get project root directory"""
        # Check if PROJECT_ROOT is set in environment
        if "PROJECT_ROOT" in os.environ:
            return Path(os.environ["PROJECT_ROOT"])
        
        # Otherwise, find it relative to this file
        current_file = Path(__file__)
        for parent in current_file.parents:
            if (parent / "config" / "config.yaml").exists():
                return parent
        
        # Default to current working directory
        return Path.cwd()
    
    def _load_environment(self):
        """Load environment variables from .env file"""
        if self.env_path.exists():
            load_dotenv(self.env_path)
            logger.info(f"Environment variables loaded from {self.env_path}")
        else:
            logger.warning(f"Environment file not found: {self.env_path}")
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as file:
                config_content = file.read()
                
            # Replace environment variables in config
            config_content = self._substitute_env_vars(config_content)
            
            # Parse YAML
            config = yaml.safe_load(config_content)
            return config
            
        except FileNotFoundError:
            logger.error(f"Configuration file not found: {self.config_path}")
            return {}
        except yaml.YAMLError as e:
            logger.error(f"Error parsing configuration file: {e}")
            return {}
    
    def _substitute_env_vars(self, content: str) -> str:
        """Substitute environment variables in configuration content"""
        template = string.Template(content)
        return template.safe_substitute(os.environ)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key (supports dot notation)
        
        Args:
            key: Configuration key (e.g., 'database.host')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self._config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            logger.warning(f"Configuration key '{key}' not found, using default: {default}")
            return default
    
    def get_database_config(self) -> Dict[str, Any]:
        """Get database configuration"""
        return {
            'host': self.get('database.host', 'localhost'),
            'port': self.get('database.port', 5432),
            'database': self.get('database.name', 'smart_retail_db'),
            'user': self.get('database.user', 'postgres'),
            'password': self.get('database.password', ''),
            'options': f"-c search_path={self.get('database.schema', 'retail_analytics')}"
        }
    
    def get_ml_config(self, model_name: str) -> Dict[str, Any]:
        """
        Get ML model configuration
        
        Args:
            model_name: Name of the ML model
            
        Returns:
            Model configuration dictionary
        """
        return self.get(f'ml.{model_name}', {})
    
    def get_etl_config(self) -> Dict[str, Any]:
        """Get ETL configuration"""
        return self.get('etl', {})
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration"""
        return self.get('api', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration"""
        return self.get('logging', {})
    
    def get_data_paths(self) -> Dict[str, str]:
        """Get data directory paths"""
        base_paths = self.get('data_sources', {})
        
        return {
            'raw': base_paths.get('raw_data_path', 'data/raw'),
            'processed': base_paths.get('processed_data_path', 'data/processed'),
            'models': base_paths.get('models_path', 'models')
        }
    
    def reload(self):
        """Reload configuration from file"""
        self._load_environment()
        self._config = self._load_config()
        logger.info("Configuration reloaded")


# Global configuration instance
_config_loader = None


def get_config_loader() -> ConfigLoader:
    """Get global configuration loader instance"""
    global _config_loader
    if _config_loader is None:
        _config_loader = ConfigLoader()
    return _config_loader


def get_config(key: str, default: Any = None) -> Any:
    """
    Convenience function to get configuration value
    
    Args:
        key: Configuration key
        default: Default value
        
    Returns:
        Configuration value
    """
    return get_config_loader().get(key, default)


def get_database_config() -> Dict[str, Any]:
    """Get database configuration"""
    return get_config_loader().get_database_config()


def get_ml_config(model_name: str) -> Dict[str, Any]:
    """Get ML model configuration"""
    return get_config_loader().get_ml_config(model_name)


def get_data_paths() -> Dict[str, str]:
    """Get data paths configuration"""
    return get_config_loader().get_data_paths()


if __name__ == "__main__":
    # Test configuration loader
    config = get_config_loader()
    print("Database config:", config.get_database_config())
    print("Data paths:", config.get_data_paths())
    print("ML config:", config.get_ml_config('customer_segmentation'))
    refresh_interval: int = 3600  # seconds

    plotly_enabled: bool = True
    plotly_host: str = "0.0.0.0"
    plotly_port: int = 8050
    plotly_debug: bool = False


@dataclass
class DatabaseConfig:
    """Database configuration"""
    host: str = "localhost"
    port: int = 5432
    database: str = "retail_analytics"
    user: str = "postgres"
    password: str = ""
    pool_size: int = 10
    max_overflow: int = 20


@dataclass
class MLConfig:
    """Machine Learning configuration"""
    models_dir: str = "models"
    random_state: int = 42
    n_clusters: int = 5
    train_test_split: float = 0.8


@dataclass
class ETLConfig:
    """ETL configuration"""
    batch_size: int = 1000
    max_workers: int = 4
    timeout: int = 300


@dataclass
class StreamingConfig:
    """Streaming configuration"""
    buffer_size: int = 1000
    batch_interval: int = 5


@dataclass
class DashboardConfig:
    """Dashboard configuration"""
    host: str = "localhost"
    port: int = 8501
    theme: str = "light"


@dataclass
class LoggingConfig:
    """Logging configuration"""
    level: str = "INFO"
    log_dir: str = "logs"
    max_file_size: int = 10485760  # 10MB
    backup_count: int = 5
    format: str = "json"


@dataclass
class ApplicationConfig:
    """Main application configuration"""
    app_name: str = "Smart Retail Analytics"
    version: str = "1.0.0"
    environment: str = "development"
    debug: bool = True

    # Component configurations
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    etl: ETLConfig = field(default_factory=ETLConfig)
    streaming: StreamingConfig = field(default_factory=StreamingConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


class ConfigLoader:
    """Configuration loader with multiple sources support"""

    def __init__(self, config_file: Optional[str] = None):
        self.config_file = config_file or "config/config.yaml"
        self.config_path = Path(self.config_file)
        self._config: Optional[ApplicationConfig] = None

    def load_config(self) -> ApplicationConfig:
        """Load configuration from multiple sources"""
        if self._config is not None:
            return self._config

        # Start with default configuration
        config_dict = {}

        # Load from YAML file if exists
        if self.config_path.exists():
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    yaml_config = yaml.safe_load(f)
                    if yaml_config:
                        config_dict.update(yaml_config)
                logger.info(f"Loaded configuration from {self.config_path}")
            except Exception as e:
                logger.warning(f"Failed to load config file {self.config_path}: {e}")

        # Override with environment variables
        env_overrides = self._load_env_variables()
        config_dict = self._merge_configs(config_dict, env_overrides)

        # Create configuration object
        self._config = self._create_config_object(config_dict)

        logger.info(f"Configuration loaded for environment: {self._config.environment}")
        return self._config

    def _load_env_variables(self) -> Dict[str, Any]:
        """Load configuration from environment variables"""
        env_config = {}

        # Database configuration
        if os.getenv('DB_HOST'):
            env_config.setdefault('database', {})['host'] = os.getenv('DB_HOST')
        if os.getenv('DB_PORT'):
            env_config.setdefault('database', {})['port'] = int(os.getenv('DB_PORT'))
        if os.getenv('DB_NAME'):
            env_config.setdefault('database', {})['database'] = os.getenv('DB_NAME')
        if os.getenv('DB_USER'):
            env_config.setdefault('database', {})['user'] = os.getenv('DB_USER')
        if os.getenv('DB_PASSWORD'):
            env_config.setdefault('database', {})['password'] = os.getenv('DB_PASSWORD')
        if os.getenv('DB_SCHEMA'):
            env_config.setdefault('database', {})['schema'] = os.getenv('DB_SCHEMA')

        # Application configuration
        if os.getenv('APP_ENV'):
            env_config['environment'] = os.getenv('APP_ENV')
        if os.getenv('DEBUG'):
            env_config['debug'] = os.getenv('DEBUG').lower() in ('true', '1', 'yes')
        if os.getenv('LOG_LEVEL'):
            env_config.setdefault('logging', {})['level'] = os.getenv('LOG_LEVEL')

        # Power BI configuration
        if os.getenv('POWER_BI_CLIENT_ID'):
            env_config.setdefault('dashboard', {})['power_bi_client_id'] = os.getenv('POWER_BI_CLIENT_ID')
            env_config.setdefault('dashboard', {})['power_bi_enabled'] = True

        # Kafka configuration
        if os.getenv('KAFKA_BOOTSTRAP_SERVERS'):
            env_config.setdefault('streaming', {})['kafka_bootstrap_servers'] = os.getenv('KAFKA_BOOTSTRAP_SERVERS')
            env_config.setdefault('streaming', {})['enabled'] = True

        return env_config

    def _merge_configs(self, base_config: Dict, override_config: Dict) -> Dict:
        """Recursively merge configuration dictionaries"""
        merged = base_config.copy()

        for key, value in override_config.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = self._merge_configs(merged[key], value)
            else:
                merged[key] = value

        return merged

    def _create_config_object(self, config_dict: Dict[str, Any]) -> ApplicationConfig:
        """Create configuration object from dictionary"""
        try:
            # Create nested configuration objects
            database_config = DatabaseConfig(**config_dict.get('database', {}))
            ml_config = MLConfig(**config_dict.get('ml', {}))
            etl_config = ETLConfig(**config_dict.get('etl', {}))
            streaming_config = StreamingConfig(**config_dict.get('streaming', {}))
            dashboard_config = DashboardConfig(**config_dict.get('dashboard', {}))
            logging_config = LoggingConfig(**config_dict.get('logging', {}))

            # Create main configuration object
            app_config = ApplicationConfig(
                app_name=config_dict.get('app_name', 'Smart Retail Analytics'),
                version=config_dict.get('version', '1.0.0'),
                environment=config_dict.get('environment', 'development'),
                debug=config_dict.get('debug', True),
                database=database_config,
                ml=ml_config,
                etl=etl_config,
                streaming=streaming_config,
                dashboard=dashboard_config,
                logging=logging_config
            )

            return app_config

        except Exception as e:
            logger.error(f"Failed to create configuration object: {e}")
            # Return default configuration
            return ApplicationConfig()

    def save_config(self, config: ApplicationConfig):
        """Save configuration to YAML file"""
        try:
            # Create config directory if it doesn't exist
            self.config_path.parent.mkdir(parents=True, exist_ok=True)

            # Convert config to dictionary
            config_dict = self._config_to_dict(config)

            # Save to YAML file
            with open(self.config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, default_flow_style=False, indent=2)

            logger.info(f"Configuration saved to {self.config_path}")

        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")

    def _config_to_dict(self, config: ApplicationConfig) -> Dict[str, Any]:
        """Convert configuration object to dictionary"""
        import dataclasses

        def convert_dataclass(obj):
            if dataclasses.is_dataclass(obj):
                result = {}
                for field in dataclasses.fields(obj):
                    value = getattr(obj, field.name)
                    if dataclasses.is_dataclass(value):
                        result[field.name] = convert_dataclass(value)
                    else:
                        result[field.name] = value
                return result
            return obj

        return convert_dataclass(config)


# Global configuration instance
_config_loader: Optional[ConfigLoader] = None
_application_config: Optional[ApplicationConfig] = None


def get_config(config_file: Optional[str] = None) -> ApplicationConfig:
    """
    Get application configuration

    Args:
        config_file: Path to configuration file

    Returns:
        ApplicationConfig instance
    """
    global _config_loader, _application_config

    if _application_config is None:
        _config_loader = ConfigLoader(config_file)
        _application_config = _config_loader.load_config()

    return _application_config


def get_database_config() -> Dict[str, Any]:
    """Get database configuration as dictionary"""
    config = get_config()
    db_config = config.database

    return {
        'host': db_config.host,
        'port': db_config.port,
        'database': db_config.database,
        'user': db_config.user,
        'password': db_config.password
    }


def get_ml_config() -> MLConfig:
    """Get machine learning configuration"""
    return get_config().ml


def get_etl_config() -> ETLConfig:
    """Get ETL configuration"""
    return get_config().etl


def get_streaming_config() -> StreamingConfig:
    """Get streaming configuration"""
    return get_config().streaming


def is_production() -> bool:
    """Check if running in production environment"""
    return get_config().environment.lower() == 'production'


def is_debug_mode() -> bool:
    """Check if debug mode is enabled"""
    return get_config().debug
