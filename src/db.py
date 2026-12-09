"""
MongoDB Atlas storage: saves each user's risk profile, goals and AI chat history.

Collections (MongoDB creates them automatically on first insert):
- users : one document per username -> {_id, profile, goals, created_at, updated_at}
- chats : one document per chat message -> {username, role, content, ts}

Why a separate `chats` collection: chat history keeps growing, and a MongoDB document
has a 16 MB limit, so each message is its own small document instead of one big array.

The connection string comes from Streamlit secrets (MONGODB_URI) or an environment
variable, never hard-coded. If it is missing, the app still runs, just without saving.
"""
import os
from datetime import datetime, timezone

DB_NAME = "investment_advisor"


def _uri():
    try:
        import streamlit as st
        if "MONGODB_URI" in st.secrets:
            return st.secrets["MONGODB_URI"]
    except Exception:
        pass
    return os.environ.get("MONGODB_URI")


def connect():
    """Returns the database, or None if MONGODB_URI is not set / Atlas is unreachable."""
    uri = _uri()
    if not uri:
        return None
    from pymongo import MongoClient
    client = MongoClient(uri, serverSelectionTimeoutMS=5000)
    client.admin.command("ping")  # fail fast if the URI or network access is wrong
    db = client[DB_NAME]
    db.chats.create_index([("username", 1), ("ts", 1)])  # fast "get this user's chat"
    return db


def clean_username(name: str) -> str:
    return (name or "").strip().lower()


def _now():
    return datetime.now(timezone.utc)


# ---------------- users ----------------
def get_user(db, username: str) -> dict:
    return db.users.find_one({"_id": username}) or {}


def save_profile(db, username: str, profile: dict):
    db.users.update_one({"_id": username},
                        {"$set": {"profile": profile, "updated_at": _now()},
                         "$setOnInsert": {"created_at": _now()}},
                        upsert=True)


def save_goals(db, username: str, goals: list):
    db.users.update_one({"_id": username},
                        {"$set": {"goals": goals, "updated_at": _now()},
                         "$setOnInsert": {"created_at": _now()}},
                        upsert=True)


# ---------------- chat ----------------
def get_chat(db, username: str, limit: int = 50) -> list:
    msgs = list(db.chats.find({"username": username}, {"_id": 0, "role": 1, "content": 1})
                .sort("ts", -1).limit(limit))
    return msgs[::-1]  # oldest first


def add_chat(db, username: str, role: str, content: str):
    db.chats.insert_one({"username": username, "role": role, "content": content, "ts": _now()})


def clear_chat(db, username: str):
    db.chats.delete_many({"username": username})
