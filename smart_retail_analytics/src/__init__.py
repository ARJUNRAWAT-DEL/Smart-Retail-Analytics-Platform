"""
Smart Retail Analytics Platform
Advanced AI/ML-powered retail analytics with comprehensive data processing and insights
"""

__version__ = '1.4.0'
__author__ = 'Smart Retail Analytics Team'

# Import core modules that are always available
from . import utils
from . import ml
from . import data_quality

# Import optional modules conditionally
__all__ = ['utils', 'ml', 'data_quality']

# Try to import optional API module
try:
    from . import api
    __all__.append('api')
except ImportError:
    api = None

# Try to import optional dashboard module
try:
    from . import dashboard
    __all__.append('dashboard')
except ImportError:
    dashboard = None

# Try to import optional integrations module
try:
    from . import integrations
    __all__.append('integrations')
except ImportError:
    integrations = None
