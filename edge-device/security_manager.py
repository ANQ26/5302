import os
import json
import time
import logging
import hashlib
import hmac
import base64
from typing import Dict, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum


try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    CRYPTOGRAPHY_AVAILABLE = True
except ImportError:
    CRYPTOGRAPHY_AVAILABLE = False


try:
    import jwt
    JWT_AVAILABLE = True
except ImportError:
    JWT_AVAILABLE = False


class EncryptionAlgorithm(Enum):
    AES_256_GCM = "AES-256-GCM"
    CHACHA20_POLY1305 = "ChaCha20-Poly1305"


@dataclass
class EncryptedData:
    ciphertext: bytes
    nonce: bytes
    associated_data: Optional[bytes] = None
    algorithm: str = "AES-256-GCM"


class SecurityManager:
    DEFAULT_IV_LENGTH = 12
    DEFAULT_KEY_LENGTH = 32
    
    def __init__(self,
                 encryption_key: str = None,
                 jwt_secret: str = None,
                 enable_encryption: bool = True,
                 enable_authentication: bool = True,
                 encryption_algorithm: EncryptionAlgorithm = EncryptionAlgorithm.AES_256_GCM,
                 logger: Optional[logging.Logger] = None):
        
        self.logger = logger or logging.getLogger(__name__)
        self.enable_encryption = enable_encryption
        self.enable_authentication = enable_authentication
        self.encryption_algorithm = encryption_algorithm
        
        if encryption_key:
            self.encryption_key = self._derive_key(encryption_key)
        else:
            self.encryption_key = self._generate_key()
            self.logger.warning("No encryption key provided, generated temporary key")
        
        self.jwt_secret = jwt_secret or os.urandom(32).hex()
        self._current_token = None
        self._token_expiry = 0
        
        if not CRYPTOGRAPHY_AVAILABLE and enable_encryption:
            self.logger.warning(
                "cryptography library not installed. "
                "Install with: pip install cryptography"
            )
            self.enable_encryption = False
        
        if not JWT_AVAILABLE and enable_authentication:
            self.logger.warning(
                "PyJWT library not installed. "
                "Install with: pip install pyjwt"
            )
            self.enable_authentication = False
        
        self.logger.info(
            f"SecurityManager initialized: "
            f"encryption={'enabled' if self.enable_encryption else 'disabled'}, "
            f"authentication={'enabled' if self.enable_authentication else 'disabled'}"
        )
    
    def _derive_key(self, password: str) -> bytes:
        if CRYPTOGRAPHY_AVAILABLE:
            salt = b'noise_monitor_salt_2024'
            kdf = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=self.DEFAULT_KEY_LENGTH,
                salt=salt,
                iterations=100000,
            )
            return kdf.derive(password.encode('utf-8'))
        else:
            return hashlib.sha256(password.encode('utf-8')).digest()
    
    def _generate_key(self) -> bytes:
        return os.urandom(self.DEFAULT_KEY_LENGTH)
    
    def encrypt(self, plaintext: bytes, associated_data: bytes = None) -> Tuple[bytes, bytes]:
        if not self.enable_encryption or not CRYPTOGRAPHY_AVAILABLE:
            return plaintext, b''
        
        try:
            aesgcm = AESGCM(self.encryption_key)
            nonce = os.urandom(self.DEFAULT_IV_LENGTH)
            
            ciphertext = aesgcm.encrypt(nonce, plaintext, associated_data)
            
            return ciphertext, nonce
            
        except Exception as e:
            self.logger.error(f"Encryption error: {e}")
            return plaintext, b''
    
    def encrypt_json(self, data: Dict, associated_data: bytes = None) -> Dict:
        plaintext = json.dumps(data, ensure_ascii=False).encode('utf-8')
        
        if not self.enable_encryption:
            return {
                'data': data,
                'encrypted': False,
                'timestamp': time.time()
            }
        
        ciphertext, nonce = self.encrypt(plaintext, associated_data)
        
        return {
            'ciphertext': base64.b64encode(ciphertext).decode('utf-8'),
            'nonce': base64.b64encode(nonce).decode('utf-8'),
            'encrypted': True,
            'algorithm': self.encryption_algorithm.value,
            'timestamp': time.time()
        }
    
    def decrypt(self, ciphertext: bytes, nonce: bytes, associated_data: bytes = None) -> Optional[bytes]:
        if not self.enable_encryption or not CRYPTOGRAPHY_AVAILABLE:
            return ciphertext
        
        if not nonce:
            return ciphertext
        
        try:
            aesgcm = AESGCM(self.encryption_key)
            plaintext = aesgcm.decrypt(nonce, ciphertext, associated_data)
            return plaintext
            
        except Exception as e:
            self.logger.error(f"Decryption error: {e}")
            return None
    
    def decrypt_json(self, encrypted_data: Dict, associated_data: bytes = None) -> Optional[Dict]:
        if not encrypted_data.get('encrypted', False):
            return encrypted_data.get('data')
        
        try:
            ciphertext = base64.b64decode(encrypted_data['ciphertext'])
            nonce = base64.b64decode(encrypted_data['nonce'])
            
            plaintext = self.decrypt(ciphertext, nonce, associated_data)
            
            if plaintext:
                return json.loads(plaintext.decode('utf-8'))
            return None
            
        except Exception as e:
            self.logger.error(f"JSON decryption error: {e}")
            return None
    
    def generate_hmac(self, data: Dict, key: bytes = None) -> str:
        key = key or self.encryption_key
        message = json.dumps(data, sort_keys=True, ensure_ascii=False).encode('utf-8')
        signature = hmac.new(key, message, hashlib.sha256)
        return signature.hexdigest()
    
    def verify_hmac(self, data: Dict, signature: str, key: bytes = None) -> bool:
        expected = self.generate_hmac(data, key)
        return hmac.compare_digest(expected, signature)
    
    def generate_token(self, node_id: str, expires_in_hours: int = 24) -> Optional[str]:
        if not JWT_AVAILABLE:
            self.logger.warning("JWT not available, cannot generate token")
            return None
        
        try:
            now = datetime.utcnow()
            payload = {
                'sub': node_id,
                'iat': now,
                'exp': now + timedelta(hours=expires_in_hours),
                'type': 'edge_node',
                'version': '1.0'
            }
            
            token = jwt.encode(payload, self.jwt_secret, algorithm='HS256')
            self._current_token = token
            self._token_expiry = (now + timedelta(hours=expires_in_hours)).timestamp()
            
            return token
            
        except Exception as e:
            self.logger.error(f"Token generation error: {e}")
            return None
    
    def verify_token(self, token: str) -> Tuple[bool, Optional[Dict]]:
        if not JWT_AVAILABLE:
            return False, None
        
        try:
            payload = jwt.decode(token, self.jwt_secret, algorithms=['HS256'])
            return True, payload
            
        except jwt.ExpiredSignatureError:
            self.logger.warning("Token has expired")
            return False, None
        except jwt.InvalidTokenError as e:
            self.logger.warning(f"Invalid token: {e}")
            return False, None
    
    def get_current_token(self) -> Optional[str]:
        if self._current_token and time.time() < self._token_expiry:
            return self._current_token
        return None
    
    def is_token_valid(self) -> bool:
        if not self._current_token:
            return False
        return time.time() < self._token_expiry
    
    def hash_data(self, data: str, algorithm: str = 'sha256') -> str:
        hash_func = hashlib.new(algorithm)
        hash_func.update(data.encode('utf-8'))
        return hash_func.hexdigest()
    
    def hash_file(self, filepath: str, algorithm: str = 'sha256') -> Optional[str]:
        try:
            hash_func = hashlib.new(algorithm)
            with open(filepath, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    hash_func.update(chunk)
            return hash_func.hexdigest()
        except Exception as e:
            self.logger.error(f"File hashing error: {e}")
            return None
    
    def sign_payload(self, payload: Dict) -> Dict:
        timestamp = time.time()
        
        payload_with_meta = {
            **payload,
            '_timestamp': timestamp,
            '_nonce': os.urandom(16).hex()
        }
        
        signature = self.generate_hmac(payload_with_meta)
        
        return {
            'payload': payload_with_meta,
            'signature': signature,
            'signed_at': timestamp
        }
    
    def verify_signed_payload(self, signed_data: Dict) -> Tuple[bool, Optional[Dict]]:
        try:
            payload = signed_data['payload']
            signature = signed_data['signature']
            
            expected_signature = self.generate_hmac(payload)
            
            if not hmac.compare_digest(expected_signature, signature):
                return False, None
            
            return True, payload
            
        except Exception as e:
            self.logger.error(f"Signature verification error: {e}")
            return False, None
    
    def anonymize_location(self, latitude: float, longitude: float, precision: int = 3) -> Tuple[float, float]:
        return (
            round(latitude, precision),
            round(longitude, precision)
        )
    
    def get_security_headers(self) -> Dict:
        headers = {}
        
        if self.enable_authentication:
            token = self.get_current_token()
            if token:
                headers['Authorization'] = f'Bearer {token}'
        
        if self.enable_encryption:
            headers['X-Encryption-Algorithm'] = self.encryption_algorithm.value
        
        return headers
    
    def get_status(self) -> Dict:
        return {
            'encryption_enabled': self.enable_encryption,
            'encryption_algorithm': self.encryption_algorithm.value,
            'authentication_enabled': self.enable_authentication,
            'token_valid': self.is_token_valid(),
            'token_expires_at': self._token_expiry if self._token_expiry > 0 else None,
            'cryptography_available': CRYPTOGRAPHY_AVAILABLE,
            'jwt_available': JWT_AVAILABLE
        }


def create_security_manager(config: Dict = None, logger: logging.Logger = None) -> SecurityManager:
    config = config or {}
    
    security_config = config.get('security', {})
    encryption_config = security_config.get('encryption', {})
    auth_config = security_config.get('authentication', {})
    
    algorithm_str = encryption_config.get('algorithm', 'AES-256-GCM')
    if algorithm_str == 'AES-256-GCM':
        algorithm = EncryptionAlgorithm.AES_256_GCM
    else:
        algorithm = EncryptionAlgorithm.AES_256_GCM
    
    return SecurityManager(
        encryption_key=encryption_config.get('key'),
        jwt_secret=auth_config.get('jwt_secret'),
        enable_encryption=encryption_config.get('enabled', True),
        enable_authentication=auth_config.get('enabled', True),
        encryption_algorithm=algorithm,
        logger=logger
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    print("Testing Security Manager")
    print("=" * 50)
    
    security = SecurityManager(
        encryption_key="test_encryption_key_32_bytes_123456",
        jwt_secret="test_jwt_secret_key"
    )
    
    print(f"\nStatus: {security.get_status()}")
    
    test_data = {
        "node_id": "test_001",
        "noise_type": "traffic",
        "db_level": 75.5,
        "timestamp": datetime.now().isoformat()
    }
    
    print(f"\nOriginal data: {test_data}")
    
    encrypted = security.encrypt_json(test_data)
    print(f"\nEncrypted: {json.dumps(encrypted, indent=2)}")
    
    decrypted = security.decrypt_json(encrypted)
    print(f"\nDecrypted: {decrypted}")
    
    signed = security.sign_payload(test_data)
    print(f"\nSigned payload: {json.dumps(signed, indent=2)[:200]}...")
    
    is_valid, verified_payload = security.verify_signed_payload(signed)
    print(f"\nSignature valid: {is_valid}")
    
    token = security.generate_token("test_001", expires_in_hours=1)
    print(f"\nGenerated token: {token[:50]}...")
    
    is_valid, payload = security.verify_token(token)
    print(f"Token valid: {is_valid}")
    if payload:
        print(f"Token payload: {payload}")
