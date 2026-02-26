import bcrypt
import jwt
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

import config
from database import db_manager

logger = logging.getLogger(__name__)


def hash_password(plain: str) -> str:
    return bcrypt.hashpw(plain.encode(), bcrypt.gensalt()).decode()


def verify_password(plain: str, hashed: str) -> bool:
    return bcrypt.checkpw(plain.encode(), hashed.encode())


def create_token(username: str) -> str:
    payload = {
        "sub": username,
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=config.JWT_EXPIRY_MINUTES),
    }
    return jwt.encode(payload, config.JWT_SECRET, algorithm=config.JWT_ALGORITHM)


def verify_token(token: str) -> str:
    try:
        payload = jwt.decode(
            token, config.JWT_SECRET, algorithms=[config.JWT_ALGORITHM]
        )
        return payload["sub"]
    except jwt.ExpiredSignatureError:
        raise ValueError("Token expired")
    except jwt.InvalidTokenError:
        raise ValueError("Invalid token")


def authenticate(username: str, password: str) -> Optional[str]:
    row = db_manager.get_user(username)
    if row and verify_password(password, row["hashed_password"]):
        return create_token(username)
    return None


def create_default_user() -> None:
    existing = db_manager.get_user(config.DEFAULT_ADMIN_USER)
    if not existing:
        hashed = hash_password(config.DEFAULT_ADMIN_PASS)
        db_manager.insert_user(config.DEFAULT_ADMIN_USER, hashed)
        logger.info("Default admin user created.")
