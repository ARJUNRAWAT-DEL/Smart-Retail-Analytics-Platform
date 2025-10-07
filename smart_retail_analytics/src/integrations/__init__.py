"""
Integrations package for Smart Retail Analytics Platform
External API integrations and data connectors
"""

# Try to import integration components
try:
    from .external_apis import ExternalAPIManager

    __all__ = ['ExternalAPIManager']

    # Try social media connector (optional)
    try:
        from .social_media import SocialMediaConnector
        __all__.append('SocialMediaConnector')
    except ImportError:
        pass

    # Try ERP connector (optional)
    try:
        from .erp_connector import ERPConnector
        __all__.append('ERPConnector')
    except ImportError:
        pass

except ImportError as e:
    # Integration components not available
    print(f"Warning: Integration components not available - {e}")
    print("Install with: pip install requests aiohttp")

    __all__ = []

__version__ = '1.4.0'
