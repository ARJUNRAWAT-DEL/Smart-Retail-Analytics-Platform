"""
API package for Smart Retail Analytics Platform
REST API endpoints, WebSocket handlers, and authentication
"""

# Try to import FastAPI components
try:
    from .fastapi_app import app, get_app
    from .auth import get_auth_manager, get_current_user
    from .websocket_handler import WebSocketManager

    __all__ = [
        'app',
        'get_app',
        'get_auth_manager',
        'get_current_user',
        'WebSocketManager'
    ]

except ImportError as e:
    # FastAPI not available - create placeholder
    print(f"Warning: API components not available - {e}")
    print("Install with: pip install fastapi uvicorn")

    __all__ = []

__version__ = '1.3.0'
