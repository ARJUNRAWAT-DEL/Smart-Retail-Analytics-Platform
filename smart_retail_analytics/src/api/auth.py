"""
Authentication and Authorization for Smart Retail Analytics Platform
JWT-based authentication with role-based access control
"""

from fastapi import HTTPException, Depends, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import jwt
from passlib.context import CryptContext
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import json
from pathlib import Path
from enum import Enum

from ..utils.logger import get_logger
from ..utils.config_loader import get_config

logger = get_logger(__name__)
config = get_config()

# Security configuration
SECRET_KEY = "your-secret-key-here"  # In production, use environment variable
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Password hashing
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
security = HTTPBearer()

class UserRole(str, Enum):
    ADMIN = "admin"
    ANALYST = "analyst"
    VIEWER = "viewer"

class Permission(str, Enum):
    READ_DATA = "read_data"
    WRITE_DATA = "write_data"
    DELETE_DATA = "delete_data"
    RUN_ML_MODELS = "run_ml_models"
    MANAGE_USERS = "manage_users"
    VIEW_SYSTEM_STATS = "view_system_stats"
    CONFIGURE_SYSTEM = "configure_system"

# Role-based permissions
ROLE_PERMISSIONS = {
    UserRole.ADMIN: [
        Permission.READ_DATA,
        Permission.WRITE_DATA,
        Permission.DELETE_DATA,
        Permission.RUN_ML_MODELS,
        Permission.MANAGE_USERS,
        Permission.VIEW_SYSTEM_STATS,
        Permission.CONFIGURE_SYSTEM
    ],
    UserRole.ANALYST: [
        Permission.READ_DATA,
        Permission.WRITE_DATA,
        Permission.RUN_ML_MODELS,
        Permission.VIEW_SYSTEM_STATS
    ],
    UserRole.VIEWER: [
        Permission.READ_DATA
    ]
}

class User:
    """User model"""

    def __init__(self, username: str, email: str, role: UserRole,
                hashed_password: str, is_active: bool = True):
        self.username = username
        self.email = email
        self.role = role
        self.hashed_password = hashed_password
        self.is_active = is_active
        self.created_at = datetime.now()
        self.last_login = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "username": self.username,
            "email": self.email,
            "role": self.role.value,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat(),
            "last_login": self.last_login.isoformat() if self.last_login else None
        }

    def has_permission(self, permission: Permission) -> bool:
        """Check if user has specific permission"""
        return permission in ROLE_PERMISSIONS.get(self.role, [])

class AuthManager:
    """Authentication and authorization manager"""

    def __init__(self, users_file: str = "config/users.json"):
        self.users_file = Path(users_file)
        self.users: Dict[str, User] = {}
        self._load_users()

        # Create default admin user if no users exist
        if not self.users:
            self._create_default_admin()

    def _load_users(self):
        """Load users from file"""
        try:
            if self.users_file.exists():
                with open(self.users_file, 'r') as f:
                    users_data = json.load(f)

                for username, user_data in users_data.items():
                    user = User(
                        username=user_data['username'],
                        email=user_data['email'],
                        role=UserRole(user_data['role']),
                        hashed_password=user_data['hashed_password'],
                        is_active=user_data.get('is_active', True)
                    )

                    if 'created_at' in user_data:
                        user.created_at = datetime.fromisoformat(user_data['created_at'])
                    if 'last_login' in user_data and user_data['last_login']:
                        user.last_login = datetime.fromisoformat(user_data['last_login'])

                    self.users[username] = user

                logger.info(f"Loaded {len(self.users)} users from {self.users_file}")

        except Exception as e:
            logger.error(f"Failed to load users: {e}")

    def _save_users(self):
        """Save users to file"""
        try:
            # Create directory if it doesn't exist
            self.users_file.parent.mkdir(parents=True, exist_ok=True)

            users_data = {}
            for username, user in self.users.items():
                users_data[username] = {
                    "username": user.username,
                    "email": user.email,
                    "role": user.role.value,
                    "hashed_password": user.hashed_password,
                    "is_active": user.is_active,
                    "created_at": user.created_at.isoformat(),
                    "last_login": user.last_login.isoformat() if user.last_login else None
                }

            with open(self.users_file, 'w') as f:
                json.dump(users_data, f, indent=2)

            logger.info(f"Saved {len(self.users)} users to {self.users_file}")

        except Exception as e:
            logger.error(f"Failed to save users: {e}")

    def _create_default_admin(self):
        """Create default admin user"""
        admin_password = "admin123"  # Ensure it's under 72 bytes

        # Truncate password if too long (BCrypt limit is 72 bytes)
        if len(admin_password.encode('utf-8')) > 72:
            admin_password = admin_password[:72]

        try:
            hashed_password = pwd_context.hash(admin_password)

            admin_user = User(
                username="admin",
                email="admin@smartretail.com",
                role=UserRole.ADMIN,
                hashed_password=hashed_password
            )

            self.users["admin"] = admin_user
            self._save_users()

            logger.info("Created default admin user (username: admin, password: admin123)")
        except Exception as e:
            logger.error(f"Failed to create default admin user: {e}")

    def verify_password(self, plain_password: str, hashed_password: str) -> bool:
        """Verify password against hash"""
        return pwd_context.verify(plain_password, hashed_password)

    def hash_password(self, password: str) -> str:
        """Hash password"""
        return pwd_context.hash(password)

    def create_access_token(self, data: dict) -> str:
        """Create JWT access token"""
        to_encode = data.copy()
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
        to_encode.update({"exp": expire})

        encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
        return encoded_jwt

    def verify_token(self, token: str) -> Dict[str, Any]:
        """Verify and decode JWT token"""
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            return payload
        except jwt.ExpiredSignatureError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Token expired"
            )
        except jwt.JWTError:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate credentials"
            )

    def authenticate_user(self, username: str, password: str) -> Optional[str]:
        """Authenticate user and return access token"""
        user = self.users.get(username)

        if not user or not user.is_active:
            return None

        if not self.verify_password(password, user.hashed_password):
            return None

        # Update last login
        user.last_login = datetime.now()
        self._save_users()

        # Create access token
        access_token_data = {
            "sub": user.username,
            "email": user.email,
            "role": user.role.value
        }

        access_token = self.create_access_token(access_token_data)

        logger.info(f"User {username} authenticated successfully")
        return access_token

    def get_user(self, username: str) -> Optional[User]:
        """Get user by username"""
        return self.users.get(username)

    def create_user(self, username: str, email: str, password: str,
                    role: UserRole = UserRole.VIEWER) -> bool:
        """Create new user"""
        try:
            if username in self.users:
                logger.warning(f"User {username} already exists")
                return False

            hashed_password = self.hash_password(password)
            user = User(
                username=username,
                email=email,
                role=role,
                hashed_password=hashed_password
            )

            self.users[username] = user
            self._save_users()

            logger.info(f"Created user {username} with role {role.value}")
            return True

        except Exception as e:
            logger.error(f"Failed to create user {username}: {e}")
            return False

    def update_user(self, username: str, **kwargs) -> bool:
        """Update user information"""
        try:
            user = self.users.get(username)
            if not user:
                return False

            if 'email' in kwargs:
                user.email = kwargs['email']
            if 'role' in kwargs:
                user.role = UserRole(kwargs['role'])
            if 'is_active' in kwargs:
                user.is_active = kwargs['is_active']
            if 'password' in kwargs:
                user.hashed_password = self.hash_password(kwargs['password'])

            self._save_users()
            logger.info(f"Updated user {username}")
            return True

        except Exception as e:
            logger.error(f"Failed to update user {username}: {e}")
            return False

    def delete_user(self, username: str) -> bool:
        """Delete user"""
        try:
            if username in self.users:
                del self.users[username]
                self._save_users()
                logger.info(f"Deleted user {username}")
                return True
            return False

        except Exception as e:
            logger.error(f"Failed to delete user {username}: {e}")
            return False

    def list_users(self) -> List[Dict[str, Any]]:
        """List all users"""
        return [user.to_dict() for user in self.users.values()]

    def check_permission(self, username: str, permission: Permission) -> bool:
        """Check if user has specific permission"""
        user = self.users.get(username)
        if not user or not user.is_active:
            return False

        return user.has_permission(permission)

# Don't initialize auth_manager on import to avoid circular imports
# auth_manager = AuthManager()  # Remove this line
auth_manager = None

def get_auth_manager():
    """Get or create auth manager instance"""
    global auth_manager
    if auth_manager is None:
        auth_manager = AuthManager()
    return auth_manager

# Global auth manager instance
# auth_manager = AuthManager()

# Dependency functions
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    """Get current authenticated user"""
    try:
        token = credentials.credentials
        auth_manager = get_auth_manager()
        payload = auth_manager.verify_token(token)

        username = payload.get("sub")
        if username is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Could not validate credentials"
            )

        user = auth_manager.get_user(username)
        if user is None or not user.is_active:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User not found or inactive"
            )

        return {
            "username": user.username,
            "email": user.email,
            "role": user.role.value
        }

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Could not validate credentials"
        )

def require_permission(permission: Permission):
    """Decorator to require specific permission"""
    def permission_checker(current_user: Dict = Depends(get_current_user)) -> Dict[str, Any]:
        username = current_user.get("username")

        auth_manager = get_auth_manager()
        if not auth_manager.check_permission(username, permission):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Permission required: {permission.value}"
            )

        return current_user

    return permission_checker

def require_role(required_role: UserRole):
    """Decorator to require specific role"""
    def role_checker(current_user: Dict = Depends(get_current_user)) -> Dict[str, Any]:
        user_role = UserRole(current_user.get("role"))

        if user_role != required_role and user_role != UserRole.ADMIN:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role required: {required_role.value}"
            )

        return current_user

    return role_checker

# Admin-only dependencies
require_admin = require_role(UserRole.ADMIN)
require_analyst_or_admin = lambda: require_role(UserRole.ANALYST)

# Permission-based dependencies
require_read_data = require_permission(Permission.READ_DATA)
require_write_data = require_permission(Permission.WRITE_DATA)
require_run_ml = require_permission(Permission.RUN_ML_MODELS)
require_manage_users = require_permission(Permission.MANAGE_USERS)
