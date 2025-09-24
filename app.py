# app.py (modified version)
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from flask_session import Session
import pymongo
import bcrypt
import os
import datetime
import base64
import numpy as np
from bson.objectid import ObjectId
import nacl.secret
import nacl.utils
import nacl.bindings
import hashlib
import re
from werkzeug.utils import secure_filename
import uuid
import binascii
from markupsafe import escape
from deepface import DeepFace
import json
import cv2
import io
from PIL import Image
import tempfile
from flask_cors import CORS
import logging

# ---------- App setup ----------
app = Flask(__name__)

# Flask secret key (string) for sessions/cookies — keep as a safe encoded string
flask_secret = nacl.utils.random(nacl.secret.SecretBox.KEY_SIZE)
app.secret_key = base64.urlsafe_b64encode(flask_secret).decode('utf-8')

# Separate crypto key (raw bytes) for XChaCha20-Poly1305
def generate_key():
    return nacl.utils.random(nacl.bindings.crypto_aead_xchacha20poly1305_ietf_KEYBYTES)

app.config['CRYPTO_KEY'] = generate_key()  # bytes
app.config['SESSION_TYPE'] = 'filesystem'
app.config['SESSION_PERMANENT'] = False
app.config['SESSION_USE_SIGNER'] = True
app.config['PERMANENT_SESSION_LIFETIME'] = datetime.timedelta(hours=5)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload
app.config['FACE_SIMILARITY_THRESHOLD'] = 0.8  # Threshold for face verification (cosine similarity)

Session(app)
CORS(app, supports_credentials=True)

# logging
logging.basicConfig(level=logging.INFO)

# ---------- MongoDB connection ----------
client = pymongo.MongoClient("mongodb://localhost:27017/")
db = client["sem7-proj"]
users_collection = db["users"]
votes_collection = db["votes"]
candidates_collection = db["candidates"]

# ---------- Create defaults ----------
if users_collection.count_documents({"username": "admin"}) == 0:
    admin_password = "admin123"
    hashed_password = bcrypt.hashpw(admin_password.encode('utf-8'), bcrypt.gensalt())
    users_collection.insert_one({
        "username": "admin",
        "password": hashed_password,
        "is_admin": True,
        "face_embedding": None
    })

if candidates_collection.count_documents({}) == 0:
    candidates = [
        {"name": "TDP", "description": "Experienced leader focused on education."},
        {"name": "Bob Smith", "description": "Advocate for sustainable development."},
        {"name": "Clara Lee", "description": "Committed to transparency and justice."}
    ]
    candidates_collection.insert_many(candidates)

# ---------- Encryption helpers ----------
def encrypt_vote(vote_data, key_bytes):
    """
    Encrypts vote_data (a JSON-serializable object) using XChaCha20-Poly1305.
    Returns base64-encoded nonce and ciphertext (both strings).
    """
    vote_json = json.dumps(vote_data, default=str)
    nonce = nacl.utils.random(nacl.bindings.crypto_aead_xchacha20poly1305_ietf_NPUBBYTES)
    ciphertext = nacl.bindings.crypto_aead_xchacha20poly1305_ietf_encrypt(
        vote_json.encode('utf-8'),
        None,
        nonce,
        key_bytes
    )
    return {
        'nonce': base64.b64encode(nonce).decode('utf-8'),
        'ciphertext': base64.b64encode(ciphertext).decode('utf-8')
    }

def decrypt_vote(encrypted_package, key_bytes):
    """
    Decrypt an encrypted_package with base64 nonce and ciphertext.
    Returns Python object (vote data) or raises ValueError on failure.
    """
    try:
        nonce_b = base64.b64decode(encrypted_package['nonce'])
        ciphertext_b = base64.b64decode(encrypted_package['ciphertext'])
        decrypted = nacl.bindings.crypto_aead_xchacha20poly1305_ietf_decrypt(
            ciphertext_b,
            None,
            nonce_b,
            key_bytes
        )
        return json.loads(decrypted.decode('utf-8'))
    except Exception as e:
        raise ValueError(f"Decryption failed: {str(e)}")

# ---------- Face embedding extraction ----------
# Function to process and extract face embeddings
def get_face_embedding(face_image_data):
    temp_file_path = None
    try:
        # Convert base64 to image
        if ',' in face_image_data:
            face_image_data = face_image_data.split(',')[1]

        image_data = base64.b64decode(face_image_data)

        # Convert to numpy array for validation
        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        # Validate image
        if img is None or img.size == 0:
            raise ValueError("Invalid image data: Empty or corrupted image")

        # Quick face detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            raise ValueError("No face detected in the image")

        # Save temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as temp_file:
            temp_file.write(image_data)
            temp_file_path = temp_file.name

        # Extract embedding using DeepFace (Facenet)
        embedding_obj = DeepFace.represent(
            img_path=temp_file_path,
            model_name="Facenet",
            enforce_detection=True,
            detector_backend="opencv"
        )

        if not embedding_obj or not embedding_obj[0]['embedding']:
            raise ValueError("Failed to extract face embedding")

        # Convert numpy array to Python list (Mongo-safe)
        embedding_vector = [float(x) for x in embedding_obj[0]['embedding']]

        return embedding_vector

    except Exception as e:
        raise ValueError(f"Face embedding extraction failed: {str(e)}")

    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            try:
                os.unlink(temp_file_path)
            except:
                pass


# ---------- Face comparison ----------
def compare_face_embeddings(embedding1, embedding2, threshold=None):
    """
    Returns (is_match: bool, similarity: float)
    similarity = cosine similarity in [-1, 1]
    """
    if threshold is None:
        threshold = app.config.get('FACE_SIMILARITY_THRESHOLD', 0.8)

    try:
        if embedding1 is None or embedding2 is None:
            return False, 0.0
        emb1 = np.array(embedding1, dtype=np.float64).flatten()
        emb2 = np.array(embedding2, dtype=np.float64).flatten()
        if emb1.size == 0 or emb2.size == 0 or emb1.shape != emb2.shape:
            return False, 0.0
        dot = np.dot(emb1, emb2)
        n1 = np.linalg.norm(emb1)
        n2 = np.linalg.norm(emb2)
        if n1 == 0 or n2 == 0:
            return False, 0.0
        similarity = float(dot / (n1 * n2))  # in [-1,1]
        is_match = similarity >= threshold
        return is_match, similarity
    except Exception as e:
        app.logger.error(f"Error comparing embeddings: {str(e)}")
        return False, 0.0

# ---------- Security middleware ----------
@app.before_request
def security_middleware():
    protected_routes = ['/dashboard', '/user', '/vote']
    admin_routes = ['/dashboard']

    if request.path.startswith('/static'):
        return None

    # Protect endpoints listed above (exact match or startswith)
    for p in protected_routes:
        if request.path == p or request.path.startswith(p + '/'):
            if 'user_id' not in session:
                return redirect(url_for('login'))

    for p in admin_routes:
        if request.path == p or request.path.startswith(p + '/'):
            if 'is_admin' not in session or not session.get('is_admin'):
                return redirect(url_for('login'))

# ---------- Security headers ----------
@app.after_request
def set_security_headers(response):
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; form-action 'self';"
    response.headers['Strict-Transport-Security'] = 'max-age=31536000; includeSubDomains'
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Referrer-Policy'] = 'same-origin'
    return response

# ---------- Routes ----------
@app.route('/')
def index():
    if 'user_id' in session:
        if session.get('is_admin'):
            return redirect(url_for('dashboard'))
        return redirect(url_for('user_vote'))
    return render_template('login.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        # Generate CSRF token if not present
        if 'csrf_token' not in session:
            session['csrf_token'] = str(uuid.uuid4())

        username = request.form.get('username')
        password = request.form.get('password')
        face_image = request.form.get('face_image')  # expected base64 data URI

        # Basic sanitization & validation
        if username:
            username = escape(username)
            if re.search(r'[<>\'";()]', username):
                flash("Invalid characters in username")
                return redirect(url_for('login'))

        failed_attempts = session.get('failed_attempts', 0)
        if failed_attempts >= 5:
            flash("Too many failed login attempts. Please try again later.")
            return redirect(url_for('login'))

        if not isinstance(username, str):
            flash("Invalid username format")
            return redirect(url_for('login'))

        user = users_collection.find_one({"username": str(username)})

        if user and bcrypt.checkpw(password.encode('utf-8'), user['password']):
            session['failed_attempts'] = 0

            # Admin bypass facial verification
            if user.get('is_admin', False):
                session['user_id'] = str(user['_id'])
                session['username'] = escape(user['username'])
                session['is_admin'] = True
                session['login_time'] = datetime.datetime.now().timestamp()
                session['csrf_token'] = str(uuid.uuid4())

                # Update last login using user['_id'] directly
                try:
                    users_collection.update_one(
                        {"_id": user['_id']},
                        {"$set": {"last_login": datetime.datetime.now()}}
                    )
                except Exception as e:
                    app.logger.error(f"Failed to update admin last_login: {e}")

                flash("Welcome, Administrator!")
                return redirect(url_for('dashboard'))

            # Regular user requires face verification
            if not face_image:
                flash("Face verification required for regular users")
                return redirect(url_for('login'))

            try:
                current_face_embedding = get_face_embedding(face_image)
                if not current_face_embedding or len(current_face_embedding) == 0:
                    flash("No face detected in the image. Please try again with a clear face image.")
                    return redirect(url_for('login'))

                # Ensure user has registered face
                stored_embedding = user.get('face_embedding')
                if not stored_embedding:
                    flash("Your face has not been registered. Please contact an administrator.")
                    session['failed_attempts'] = failed_attempts + 1
                    return redirect(url_for('login'))

                # Compare embeddings
                threshold = app.config.get('FACE_SIMILARITY_THRESHOLD', 0.8)
                is_match, similarity = compare_face_embeddings(current_face_embedding, stored_embedding, threshold)
                if not is_match:
                    flash("Face verification failed. Please ensure good lighting and face the camera directly.")
                    app.logger.info(f"Face verification failed for user {username} with similarity {similarity:.4f} (threshold {threshold})")
                    session['failed_attempts'] = failed_attempts + 1
                    return redirect(url_for('login'))

                # success
                app.logger.info(f"Face verification successful for user {username} with similarity {similarity:.4f}")

            except ValueError as ve:
                msg = str(ve).lower()
                if "no face detected" in msg:
                    flash("No face detected in the image. Please try again with a clear face image.")
                elif "invalid image" in msg:
                    flash("Invalid image data. Please try capturing your face again.")
                else:
                    flash(f"Face verification failed: {str(ve)}")
                session['failed_attempts'] = failed_attempts + 1
                return redirect(url_for('login'))
            except Exception as e:
                app.logger.error(f"Face verification error: {str(e)}")
                flash("An error occurred during face verification. Please try again.")
                session['failed_attempts'] = failed_attempts + 1
                return redirect(url_for('login'))

            # successful login
            session['user_id'] = str(user['_id'])
            session['username'] = escape(user['username'])
            session['is_admin'] = False
            session['login_time'] = datetime.datetime.now().timestamp()
            session['csrf_token'] = str(uuid.uuid4())

            try:
                users_collection.update_one(
                    {"_id": user['_id']},
                    {"$set": {"last_login": datetime.datetime.now()}}
                )
            except Exception as e:
                app.logger.error(f"Failed to update last_login: {e}")

            return redirect(url_for('user_vote'))
        else:
            session['failed_attempts'] = failed_attempts + 1
            flash("Invalid username or password")

    return render_template('login.html', csrf_token=session.get('csrf_token', ''))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session or not session.get('is_admin'):
        return redirect(url_for('login'))

    total_votes = votes_collection.count_documents({})

    all_votes = list(votes_collection.find({}))
    decrypted_votes = []
    crypto_key = app.config['CRYPTO_KEY']

    for vote in all_votes:
        try:
            if vote.get("encrypted_package"):
                vote_data = decrypt_vote(vote["encrypted_package"], crypto_key)
                decrypted_votes.append(vote_data)
        except Exception as e:
            app.logger.error(f"Error decrypting vote: {str(e)}")
            # continue; don't stop dashboard load

    # Count by candidate (use safe escaping for display)
    candidate_votes = {}
    for vote in decrypted_votes:
        candidate = vote.get("candidate")
        if candidate:
            safe_candidate = escape(candidate)
            candidate_votes[safe_candidate] = candidate_votes.get(safe_candidate, 0) + 1

    leading_candidate = "No votes yet"
    if candidate_votes:
        leading_candidate = max(candidate_votes.items(), key=lambda x: x[1])[0]

    all_candidates = list(candidates_collection.find())
    vote_distribution = []
    for candidate in all_candidates:
        safe_name = escape(candidate['name'])
        vote_count = candidate_votes.get(safe_name, 0)
        vote_distribution.append({"name": safe_name, "votes": vote_count})

    total_users = users_collection.count_documents({"is_admin": {"$ne": True}})
    turnout_percentage = (total_votes / total_users * 100) if total_users > 0 else 0

    users = list(users_collection.find({"is_admin": {"$ne": True}}))
    safe_users = []
    for user in users:
        safe_user = {
            "_id": str(user["_id"]),
            "username": escape(user["username"]),
            "face_registered": "face_embedding" in user and user["face_embedding"] is not None,
            "last_login": user.get("last_login", "Never")
        }
        safe_users.append(safe_user)

    if 'csrf_token' not in session:
        session['csrf_token'] = str(uuid.uuid4())

    return render_template('dashboard.html',
                           total_votes=total_votes,
                           leading_candidate=leading_candidate,
                           vote_distribution=vote_distribution,
                           turnout_percentage=turnout_percentage,
                           users=safe_users,
                           decrypted_votes=decrypted_votes,
                           csrf_token=session.get('csrf_token', ''))

@app.route('/user')
def user_vote():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    user_id = session['user_id']
    hashed_user_id = hashlib.sha256(str(user_id).encode()).hexdigest()
    has_voted = votes_collection.count_documents({"user_id": hashed_user_id}) > 0

    candidates = list(candidates_collection.find())
    return render_template('user.html', candidates=candidates, has_voted=has_voted)

@app.route('/vote', methods=['POST'])
def vote():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    csrf_token = request.form.get('csrf_token')
    if not csrf_token or csrf_token != session.get('csrf_token'):
        flash("Invalid request. Please try again.")
        return redirect(url_for('user_vote'))

    user_id = session['user_id']
    hashed_user_id = hashlib.sha256(str(user_id).encode()).hexdigest()
    if votes_collection.count_documents({"user_id": hashed_user_id}) > 0:
        flash("You have already voted!")
        return redirect(url_for('user_vote'))

    candidate = request.form.get('candidate')
    candidate = escape(candidate) if candidate else None

    if not candidate or candidates_collection.count_documents({"name": str(candidate)}) == 0:
        flash("Invalid candidate selection")
        return redirect(url_for('user_vote'))

    crypto_key = app.config['CRYPTO_KEY']
    vote_data = {
        "user_id": str(user_id),
        "candidate": str(candidate),
        "timestamp": datetime.datetime.now().isoformat(),
        "vote_id": str(uuid.uuid4())
    }

    encrypted_package = encrypt_vote(vote_data, crypto_key)

    votes_collection.insert_one({
        "user_id": hashed_user_id,
        "encrypted_package": encrypted_package,
        "encrypted": True,
        "vote_time": datetime.datetime.now()
    })

    app.logger.info(f"Vote recorded for user ID hash: {hashed_user_id[:8]}...")
    flash("Your vote has been recorded successfully!")
    return redirect(url_for('user_vote'))

@app.route('/create_user', methods=['POST'])
def create_user():
    if 'user_id' not in session or not session.get('is_admin'):
        return redirect(url_for('login'))

    csrf_token = request.form.get('csrf_token')
    if not csrf_token or csrf_token != session.get('csrf_token'):
        flash("Invalid request. Please try again.")
        return redirect(url_for('dashboard'))

    username = request.form.get('username')
    password = request.form.get('password')

    username = escape(username) if username else None
    if not username or not password:
        flash("Username and password are required")
        return redirect(url_for('dashboard'))

    if users_collection.count_documents({"username": str(username)}) > 0:
        flash("Username already exists")
        return redirect(url_for('dashboard'))

    # Password policy
    if len(password) < 8:
        flash("Password must be at least 8 characters long")
        return redirect(url_for('dashboard'))
    if not re.search(r'[A-Z]', password):
        flash("Password must contain at least one uppercase letter")
        return redirect(url_for('dashboard'))
    if not re.search(r'[a-z]', password):
        flash("Password must contain at least one lowercase letter")
        return redirect(url_for('dashboard'))
    if not re.search(r'[0-9]', password):
        flash("Password must contain at least one number")
        return redirect(url_for('dashboard'))
    if not re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
        flash("Password must contain at least one special character")
        return redirect(url_for('dashboard'))

    hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    session_token = str(uuid.uuid4())
    users_collection.insert_one({
        "username": str(username),
        "password": hashed_password,
        "is_admin": False,
        "face_embedding": None,
        "face_registered": False,
        "session_token": session_token,
        "created_at": datetime.datetime.now(),
        "last_login": None,
        "failed_attempts": 0
    })

    flash("User created successfully. You must register their face before they can log in.")
    return redirect(url_for('dashboard'))

@app.route('/delete_user/<user_id>', methods=['POST'])
def delete_user(user_id):
    if 'user_id' not in session or not session.get('is_admin'):
        return redirect(url_for('login'))

    csrf_token = request.form.get('csrf_token')
    if not csrf_token or csrf_token != session.get('csrf_token'):
        flash("Invalid request. Please try again.")
        return redirect(url_for('dashboard'))

    try:
        if not ObjectId.is_valid(user_id):
            raise ValueError("Invalid user id")
        object_id = ObjectId(user_id)
        users_collection.delete_one({"_id": object_id})
        flash("User deleted successfully")
    except Exception as e:
        flash(f"Error deleting user: {str(e)}")

    return redirect(url_for('dashboard'))

@app.route('/register_face', methods=['POST'])
def register_face():
    if 'user_id' not in session or not session.get('is_admin'):
        return redirect(url_for('login'))

    csrf_token = request.form.get('csrf_token')
    if not csrf_token or csrf_token != session.get('csrf_token'):
        flash("Invalid request. Please try again.")
        return redirect(url_for('dashboard'))

    user_id = request.form.get('user_id')
    face_image = request.form.get('face_image')

    if not user_id or not face_image:
        flash("User ID and face image are required")
        return redirect(url_for('dashboard'))

    try:
        if not ObjectId.is_valid(user_id):
            flash("Invalid user ID format")
            return redirect(url_for('dashboard'))

        face_embedding = get_face_embedding(face_image)

        users_collection.update_one(
            {"_id": ObjectId(user_id)},
            {"$set": {
                "face_embedding": face_embedding,
                "face_registered": True,
                "face_registered_by": session.get('username'),
                "face_registered_at": datetime.datetime.now()
            }}
        )

        flash("Face registered successfully")

    except ValueError as e:
        flash(str(e))
    except Exception as e:
        app.logger.error(f"Face registration error: {str(e)}")
        flash("Unexpected error during face registration")

    return redirect(url_for('dashboard'))

# ---------- Run ----------
if __name__ == "__main__":
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])

    cert_file = "cert.pem"
    key_file = "key.pem"

    if os.path.exists(cert_file) and os.path.exists(key_file):
        app.run(
            debug=True,
            host='localhost',
            port=5000,
            ssl_context=(cert_file, key_file)
        )
        print("Running with HTTPS enabled")
    else:
        print("Running without HTTPS. For secure camera access, generate certificates with:")
        print("python generate_cert.py")
        app.run(debug=True, host='localhost', port=5000)
