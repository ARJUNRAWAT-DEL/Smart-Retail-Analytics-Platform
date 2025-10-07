"""
Cloud Integration package for Smart Retail Analytics Platform
Provides cloud deployment, scalability, and infrastructure management
"""

from .aws_services import AWSServiceManager
from .containerization import DockerManager
from .api_gateway import APIGateway

__all__ = [
    'AWSServiceManager',
    'DockerManager',
    'APIGateway'
]

__version__ = '1.0.0'
