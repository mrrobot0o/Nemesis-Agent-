import os
import json
import hashlib
import hmac
import base64
import time
import threading
import queue
import socket
import ssl
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.backends import default_backend
import numpy as np

class SecurityLayer:
    def __init__(self):
        # Initialize encryption keys
        self.symmetric_key = None
        self.private_key = None
        self.public_key = None
        self.remote_public_keys = {}

        # Initialize security parameters
        self.authenticated = False
        self.session_id = None
        self.last_activity = time.time()
        self.session_timeout = 3600  # 1 hour

        # Initialize queues
        self.command_queue = queue.Queue(maxsize=100)
        self.response_queue = queue.Queue(maxsize=100)

        # Threading
        self.running = False
        self.security_thread = None

        # Network security
        self.ssl_context = None
        self.server_socket = None
        self.client_sockets = {}

        # Biometric authentication
        self.biometric_templates = {}
        self.biometric_threshold = 0.8

        # Intrusion detection
        self.failed_attempts = 0
        self.max_attempts = 5
        self.lockout_time = 300  # 5 minutes
        self.locked_until = 0

        # Activity logging
        self.activity_log = []
        self.max_log_entries = 1000

        # Initialize security features
        self._initialize_security()

    def _initialize_security(self):
        """Initialize security components"""
        os.makedirs('security/logs', exist_ok=True)
        self._initialize_symmetric_key()
        self._initialize_asymmetric_keys()
        self._initialize_ssl_context()

    def _initialize_symmetric_key(self):
        """Initialize or load symmetric encryption key"""
        key_file = 'security/symmetric.key'
        try:
            if os.path.exists(key_file):
                with open(key_file, 'rb') as f:
                    self.symmetric_key = f.read()
            else:
                self.symmetric_key = Fernet.generate_key()
                with open(key_file, 'wb') as f:
                    f.write(self.symmetric_key)
                os.chmod(key_file, 0o600)
        except Exception as e:
            print(f"Error initializing symmetric key: {e}")

    def _initialize_asymmetric_keys(self):
        """Initialize or load asymmetric encryption keys"""
        private_key_file = 'security/private.pem'
        public_key_file = 'security/public.pem'
        try:
            if os.path.exists(private_key_file) and os.path.exists(public_key_file):
                with open(private_key_file, 'rb') as f:
                    self.private_key = serialization.load_pem_private_key(f.read(), password=None, backend=default_backend())
                with open(public_key_file, 'rb') as f:
                    self.public_key = serialization.load_pem_public_key(f.read(), backend=default_backend())
            else:
                self.private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048, backend=default_backend())
                self.public_key = self.private_key.public_key()
                with open(private_key_file, 'wb') as f:
                    f.write(self.private_key.private_bytes(encoding=serialization.Encoding.PEM, format=serialization.PrivateFormat.PKCS8, encryption_algorithm=serialization.NoEncryption()))
                with open(public_key_file, 'wb') as f:
                    f.write(self.public_key.public_bytes(encoding=serialization.Encoding.PEM, format=serialization.PublicFormat.SubjectPublicKeyInfo))
                os.chmod(private_key_file, 0o600)
        except Exception as e:
            print(f"Error initializing asymmetric keys: {e}")

    def _initialize_ssl_context(self):
        """Initialize SSL context for secure communication"""
        try:
            self.ssl_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            cert_file = 'security/server.crt'
            key_file = 'security/server.key'
            if not (os.path.exists(cert_file) and os.path.exists(key_file)):
                self._generate_self_signed_cert(cert_file, key_file)
            self.ssl_context.load_cert_chain(cert_file, key_file)
        except Exception as e:
            print(f"Error initializing SSL context: {e}")

    def _generate_self_signed_cert(self, cert_file, key_file):
        """Generate a self-signed SSL certificate"""
        from cryptography import x509
        from cryptography.x509.oid import NameOID
        import datetime

        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048, backend=default_backend())
        subject = issuer = x509.Name([
            x509.NameAttribute(NameOID.COUNTRY_NAME, "US"),
            x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, "California"),
            x509.NameAttribute(NameOID.LOCALITY_NAME, "San Francisco"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "NeuroScribe"),
            x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
        ])
        cert = x509.CertificateBuilder().subject_name(subject).issuer_name(issuer).public_key(
            private_key.public_key()
        ).serial_number(x509.random_serial_number()).not_valid_before(
            datetime.datetime.utcnow()
        ).not_valid_after(
            datetime.datetime.utcnow() + datetime.timedelta(days=365)
        ).add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False,
        ).sign(private_key, hashes.SHA256(), default_backend())

        with open(cert_file, 'wb') as f: f.write(cert.public_bytes(serialization.Encoding.PEM))
        with open(key_file, 'wb') as f: f.write(private_key.private_bytes(encoding=serialization.Encoding.PEM, format=serialization.PrivateFormat.PKCS8, encryption_algorithm=serialization.NoEncryption()))
        os.chmod(key_file, 0o600)

    def start(self):
        """Start the security layer"""
        self.running = True
        self.security_thread = threading.Thread(target=self._process_security_loop)
        self.security_thread.daemon = True
        self.security_thread.start()
        self._start_secure_server()

    def stop(self):
        """Stop the security layer"""
        self.running = False
        if self.server_socket:
            self.server_socket.close()
        for sock in self.client_sockets.values():
            sock.close()

    def _start_secure_server(self):
        """Start a secure server for communication"""
        def server_thread():
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                self.server_socket.bind(('localhost', 9999))
                self.server_socket.listen(5)
                print("Secure server started on localhost:9999")
                while self.running:
                    try:
                        client_socket, address = self.server_socket.accept()
                        ssl_client_socket = self.ssl_context.wrap_socket(client_socket, server_side=True)
                        client_id = hashlib.sha256(str(address).encode()).hexdigest()
                        self.client_sockets[client_id] = ssl_client_socket
                        handler = threading.Thread(target=self._handle_client, args=(client_id, ssl_client_socket))
                        handler.daemon = True
                        handler.start()
                        print(f"Client connected: {address} (ID: {client_id})")
                    except Exception as e:
                        if self.running: print(f"Server accept error: {e}")
            except Exception as e:
                print(f"Could not start secure server: {e}")
            finally:
                if self.server_socket: self.server_socket.close()

        thread = threading.Thread(target=server_thread)
        thread.daemon = True
        thread.start()

    def _handle_client(self, client_id, client_socket):
        """Handle communication with a client"""
        try:
            while self.running:
                data = client_socket.recv(4096)
                if not data: break
                try:
                    decrypted_data = self._decrypt_data(data)
                    response = self._process_command(client_id, decrypted_data)
                    encrypted_response = self._encrypt_data(response)
                    client_socket.send(encrypted_response)
                except Exception as e:
                    print(f"Error processing client data: {e}")
                    error_response = {'status': 'error', 'message': str(e)}
                    encrypted_response = self._encrypt_data(error_response)
                    client_socket.send(encrypted_response)
        except Exception as e:
            print(f"Client handler error for {client_id}: {e}")
        finally:
            if client_id in self.client_sockets: del self.client_sockets[client_id]
            client_socket.close()
            print(f"Client disconnected: {client_id}")

    def _process_security_loop(self):
        """Process security tasks in a separate thread"""
        while self.running:
            self._check_session_timeout()
            self._check_lockout_expiration()
            try:
                command = self.command_queue.get_nowait()
                response = self._process_security_command(command)
                self.response_queue.put(response)
            except queue.Empty:
                time.sleep(0.1)

    def _check_session_timeout(self):
        if self.authenticated and time.time() - self.last_activity > self.session_timeout:
            self._logout()
            print("Session timed out")

    def _check_lockout_expiration(self):
        if self.locked_until > 0 and time.time() > self.locked_until:
            self.locked_until = 0
            self.failed_attempts = 0
            print("Lockout expired")

    def _process_security_command(self, command):
        cmd_type = command.get('type')
        handlers = {
            'authenticate': self._authenticate,
            'logout': self._logout,
            'encrypt': self._encrypt,
            'decrypt': self._decrypt,
            'sign': self._sign,
            'verify': self._verify,
            'register_biometric': self._register_biometric,
            'authenticate_biometric': self._authenticate_biometric,
            'add_remote_key': self._add_remote_key,
            'secure_communicate': self._secure_communicate,
        }
        handler = handlers.get(cmd_type)
        if handler:
            return handler(command)
        return {'status': 'error', 'message': f'Unknown command type: {cmd_type}'}

    def _authenticate(self, command):
        """Authenticate with password"""
        if self.locked_until > 0 and time.time() < self.locked_until:
            return {'status': 'error', 'message': 'Account locked. Try again later.'}

        password = command.get('password', '')
        password_hash = hashlib.sha256(password.encode()).hexdigest()

        stored_hash = None
        hash_path = 'security/password.hash'
        if os.path.exists(hash_path):
            with open(hash_path, 'r') as f:
                stored_hash = f.read().strip()
        else:
            with open(hash_path, 'w') as f: f.write(password_hash)
            stored_hash = password_hash

        if hmac.compare_digest(password_hash, stored_hash):
            self.authenticated = True
            self.session_id = hashlib.sha256(os.urandom(32)).hexdigest()
            self.last_activity = time.time()
            self.failed_attempts = 0
            self._log_activity('authentication', 'success')
            return {'status': 'success', 'session_id': self.session_id}
        else:
            self.failed_attempts += 1
            self._log_activity('authentication', 'failed')
            if self.failed_attempts >= self.max_attempts:
                self.locked_until = time.time() + self.lockout_time
                return {'status': 'error', 'message': f'Account locked for {self.lockout_time} seconds.'}
            return {'status': 'error', 'message': 'Invalid password.', 'attempts_remaining': self.max_attempts - self.failed_attempts}

    def _logout(self, command=None):
        """Logout and end session"""
        session_id = self.session_id
        self.authenticated = False
        self.session_id = None
        self._log_activity('logout', 'success')
        return {'status': 'success', 'message': 'Logged out successfully.', 'session_id': session_id}

    def _encrypt_data(self, data):
        """Encrypt data for transmission"""
        if not self.symmetric_key: return b''
        payload = json.dumps(data).encode('utf-8')
        return Fernet(self.symmetric_key).encrypt(payload)

    def _decrypt_data(self, encrypted_data):
        """Decrypt received data"""
        if not self.symmetric_key: return {}
        payload = Fernet(self.symmetric_key).decrypt(encrypted_data)
        return json.loads(payload.decode('utf-8'))

    def _log_activity(self, activity_type, result):
        """Log security activity"""
        log_entry = {'timestamp': time.time(), 'type': activity_type, 'result': result, 'session_id': self.session_id}
        self.activity_log.append(log_entry)
        if len(self.activity_log) > self.max_log_entries:
            self.activity_log.pop(0)

        log_file = f"security/logs/activity_{time.strftime('%Y%m%d')}.log"
        with open(log_file, 'a') as f:
            f.write(json.dumps(log_entry) + '\n')

    def send_security_command(self, command):
        """Send a security command and get response"""
        self.command_queue.put(command)
        try:
            return self.response_queue.get(timeout=10)
        except queue.Empty:
            return {'status': 'error', 'message': 'Command processing timeout'}

    def is_authenticated(self):
        """Check if currently authenticated"""
        if self.authenticated and time.time() - self.last_activity > self.session_timeout:
            self._logout()
        return self.authenticated

    # Placeholder for other methods to avoid making the file too long for this response
    def _encrypt(self, command): return {'status': 'not_implemented'}
    def _decrypt(self, command): return {'status': 'not_implemented'}
    def _sign(self, command): return {'status': 'not_implemented'}
    def _verify(self, command): return {'status': 'not_implemented'}
    def _register_biometric(self, command): return {'status': 'not_implemented'}
    def _authenticate_biometric(self, command): return {'status': 'not_implemented'}
    def _add_remote_key(self, command): return {'status': 'not_implemented'}
    def _secure_communicate(self, command): return {'status': 'not_implemented'}
    def _process_command(self, client_id, command): return {'status': 'not_implemented'}
    def get_session_info(self): return {}
