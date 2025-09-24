import pymongo
import bcrypt
from pymongo import MongoClient

# Connect to MongoDB
client = MongoClient('mongodb://localhost:27017/')

# Create database
db = client['sem7-proj']

# Create collections
users = db['users']
votes = db['votes']
candidates = db['candidates']

# Create indexes for security and performance
users.create_index([('username', pymongo.ASCENDING)], unique=True)
votes.create_index([('user_id', pymongo.ASCENDING)], unique=True)

# Create default admin user
admin_password = "admin123"
hashed_password = bcrypt.hashpw(admin_password.encode('utf-8'), bcrypt.gensalt())

# Check if admin already exists
if users.count_documents({"username": "admin"}) == 0:
    users.insert_one({
        "username": "admin",
        "password": hashed_password,
        "is_admin": True,
        "face_encoding": None
    })
    print("Default admin user created")
else:
    print("Admin user already exists")

# Create default candidates
default_candidates = [
    {"name": "TDP", "description": "Experienced leader focused on education."},
    {"name": "Bob Smith", "description": "Advocate for sustainable development."},
    {"name": "Clara Lee", "description": "Committed to transparency and justice."}
]

# Check if candidates already exist
if candidates.count_documents({}) == 0:
    candidates.insert_many(default_candidates)
    print("Default candidates created")
else:
    print("Candidates already exist")

print("Database setup completed successfully!")