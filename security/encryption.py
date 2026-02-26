import json
import logging
from cryptography.fernet import Fernet

logger = logging.getLogger(__name__)

_KEY = Fernet.generate_key()
_CIPHER = Fernet(_KEY)


def encrypt_transaction(data: dict) -> str:
    raw = json.dumps(data).encode()
    return _CIPHER.encrypt(raw).decode()


def decrypt_transaction(token: str) -> dict:
    raw = _CIPHER.decrypt(token.encode())
    return json.loads(raw.decode())
