#!/usr/bin/env python3
"""
Example usage of the Qdrant + PostgreSQL LangGraph Agent API with session management
"""

import requests
import json
import time

# API base URL
BASE_URL = "http://localhost:8000"

def test_health():
    """Test the health endpoint."""
    print("🏥 Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    if response.status_code == 200:
        data = response.json()
        print(f"✅ Health check passed:")
        print(f"  - PostgreSQL: {'✅' if data['postgres_available'] else '❌'}")
        print(f"  - Qdrant: {'✅' if data['qdrant_available'] else '❌'}")
        print(f"  - Session Manager: {'✅' if data['session_manager_available'] else '❌'}")
        return True
    else:
        print(f"❌ Health check failed: {response.status_code}")
        return False

def create_session(user_id: str, session_id: str = None):
    """Create a new session."""
    print(f"📝 Creating session for user: {user_id}")
    
    data = {"user_id": user_id}
    if session_id:
        data["session_id"] = session_id
    
    response = requests.post(f"{BASE_URL}/sessions", json=data)
    if response.status_code == 200:
        session_data = response.json()
        print(f"✅ Session created: {session_data['session_id']}")
        return session_data['session_id']
    else:
        print(f"❌ Failed to create session: {response.text}")
        return None

def ask_question(question: str, session_id: str = None, user_id: str = None):
    """Ask a question to the agent."""
    print(f"❓ Asking: {question}")
    
    data = {"question": question}
    if session_id:
        data["session_id"] = session_id
    if user_id:
        data["user_id"] = user_id
    
    response = requests.post(f"{BASE_URL}/ask", json=data)
    if response.status_code == 200:
        result = response.json()
        print(f"✅ Answer: {result['answer'][:100]}...")
        print(f"   Session ID: {result['session_id']}")
        return result
    else:
        print(f"❌ Failed to get answer: {response.text}")
        return None

def get_conversation_history(session_id: str):
    """Get conversation history for a session."""
    print(f"📚 Getting conversation history for session: {session_id}")
    
    response = requests.get(f"{BASE_URL}/sessions/{session_id}/history")
    if response.status_code == 200:
        history = response.json()
        print(f"✅ Found {history['total_messages']} messages")
        return history['messages']
    else:
        print(f"❌ Failed to get history: {response.text}")
        return []

def get_user_sessions(user_id: str):
    """Get all sessions for a user."""
    print(f"👤 Getting sessions for user: {user_id}")
    
    response = requests.get(f"{BASE_URL}/users/{user_id}/sessions")
    if response.status_code == 200:
        sessions = response.json()
        print(f"✅ Found {len(sessions)} sessions")
        return sessions
    else:
        print(f"❌ Failed to get user sessions: {response.text}")
        return []

def get_session_analytics(session_id: str):
    """Get analytics for a session."""
    print(f"📊 Getting analytics for session: {session_id}")
    
    response = requests.get(f"{BASE_URL}/analytics/{session_id}")
    if response.status_code == 200:
        analytics = response.json()
        print(f"✅ Analytics:")
        print(f"  - Total questions: {analytics['total_questions']}")
        print(f"  - Avg question length: {analytics['avg_question_length']}")
        print(f"  - Avg answer length: {analytics['avg_answer_length']}")
        return analytics
    else:
        print(f"❌ Failed to get analytics: {response.text}")
        return None

def cleanup_old_sessions(days: int = 30):
    """Clean up old sessions."""
    print(f"🧹 Cleaning up sessions older than {days} days...")
    
    response = requests.post(f"{BASE_URL}/cleanup?days={days}")
    if response.status_code == 200:
        result = response.json()
        print(f"✅ Cleaned up {result['deleted_count']} sessions")
        return result
    else:
        print(f"❌ Failed to cleanup: {response.text}")
        return None

def main():
    """Main example function."""
    print("🚀 Qdrant + PostgreSQL LangGraph Agent API Example")
    print("=" * 60)
    
    # Test health
    if not test_health():
        print("❌ Health check failed. Make sure the API server is running.")
        return
    
    # Create a session
    user_id = "example_user_123"
    session_id = create_session(user_id)
    if not session_id:
        print("❌ Failed to create session. Exiting.")
        return
    
    # Ask some questions
    questions = [
        "What are the total sales for this month?",
        "How do I reset my password?",
        "Show me all customers from New York",
        "What is the company policy on vacation days?"
    ]
    
    for question in questions:
        result = ask_question(question, session_id=session_id)
        if result:
            time.sleep(1)  # Small delay between questions
    
    # Get conversation history
    history = get_conversation_history(session_id)
    print(f"\n📚 Conversation History ({len(history)} messages):")
    for i, msg in enumerate(history, 1):
        print(f"  {i}. Q: {msg.get('question', 'N/A')[:50]}...")
        print(f"     A: {msg.get('answer', 'N/A')[:50]}...")
    
    # Get session analytics
    analytics = get_session_analytics(session_id)
    
    # Get all user sessions
    user_sessions = get_user_sessions(user_id)
    
    # Create another session and ask a question
    print(f"\n🔄 Creating another session...")
    session_id_2 = create_session(user_id, "custom_session_456")
    if session_id_2:
        ask_question("What is the weather like today?", session_id=session_id_2)
    
    # Get updated user sessions
    user_sessions = get_user_sessions(user_id)
    print(f"👤 User now has {len(user_sessions)} sessions")
    
    print("\n✅ Example completed successfully!")

if __name__ == "__main__":
    main()