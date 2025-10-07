"""
Dashboard package for Smart Retail Analytics Platform
Interactive dashboards, visualizations, and embedded analytics
"""

# Try to import dashboard components
try:
    from .plotly_dashboard import SmartRetailDashboard
    from .embedded_analytics import EmbeddedAnalytics

    __all__ = [
        'SmartRetailDashboard',
        'EmbeddedAnalytics'
    ]

    # Try PowerBI connector (optional)
    try:
        from .powerbi_connector import PowerBIConnector
        __all__.append('PowerBIConnector')
    except ImportError:
        pass

except ImportError as e:
    # Dashboard components not available
    print(f"Warning: Dashboard components not available - {e}")
    print("Install with: pip install plotly dash")

    __all__ = []

__version__ = '1.4.0'
