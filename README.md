# VoteSecure - Secure Voting System

A secure voting system with facial recognition features, XChaCha20 encryption, and MongoDB storage.

## Features

- Facial recognition for user authentication
- Secure vote storage with XChaCha20 encryption
- Protection against XSS, CSRF, SQL injection, and URL bypassing
- Admin dashboard with voting statistics
- User management system
- One-vote-per-user enforcement

## Setup Instructions

1. Install MongoDB and start the MongoDB service
2. Install Python dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Set up the database:
   ```
   python setup_db.py
   ```
4. Run the application:
   ```
   python app.py
   ```
5. Access the application at http://127.0.0.1:5000

## Default Credentials

- Admin: 
  - Username: admin
  - Password: admin123

## Security Features

- Facial recognition for identity verification
- XChaCha20 encryption for vote data
- Secure session management
- Protection against common web vulnerabilities
- Password hashing with bcrypt

## Requirements

- Python 3.8+
- MongoDB
- Webcam for facial recognition