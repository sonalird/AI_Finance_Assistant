import redis
import json

redis_client = redis.Redis()

def save_session(session_id, state):
    """Save the session state to Redis."""
    try:
        redis_client.set(session_id, json.dumps(state))
    except redis.exceptions.ConnectionError:
        print("Redis is not available, starting fresh session")

def load_session(session_id):
    """Load the session state from Redis."""
    try:
        data = redis_client.get(session_id)
        return json.loads(data) if data else None
    except redis.exceptions.ConnectionError:
        print("Redis is not available, starting fresh session")
        return None
