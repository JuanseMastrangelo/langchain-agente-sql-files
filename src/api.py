from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from utils.load_config import LoadConfig
from utils.langgraph_agent import LangGraphQdrantPostgresAgent
from utils.session_manager import SessionManager
import langsmith
import uuid
from datetime import datetime

# Configure LangSmith for logging
langsmith.set_tracing_project_name("qdrant-postgres-api")

app = FastAPI(
    title="Qdrant + PostgreSQL LangGraph Agent API",
    description="API for querying both PostgreSQL database and Qdrant vector store using LangGraph with session management",
    version="1.0.0"
)

# Load configuration
config = LoadConfig()

# Initialize the agent and session manager
agent = LangGraphQdrantPostgresAgent(config)
session_manager = SessionManager(config.postgres_connection_string)

# Pydantic models
class QuestionRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None

class QuestionResponse(BaseModel):
    answer: str
    question: str
    session_id: str
    status: str
    timestamp: str

class SessionRequest(BaseModel):
    user_id: str
    session_id: Optional[str] = None

class SessionResponse(BaseModel):
    session_id: str
    user_id: str
    created_at: str
    last_activity: str
    message_count: int

class HealthResponse(BaseModel):
    status: str
    postgres_available: bool
    qdrant_available: bool
    session_manager_available: bool

class ConversationHistoryResponse(BaseModel):
    session_id: str
    messages: List[Dict[str, Any]]
    total_messages: int

# Dependency to get session manager
def get_session_manager():
    return session_manager

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check the health status of the agent and its connections."""
    return HealthResponse(
        status="healthy",
        postgres_available=agent.db is not None,
        qdrant_available=agent.qdrant_available,
        session_manager_available=session_manager is not None
    )

@app.post("/sessions", response_model=SessionResponse)
async def create_session(request: SessionRequest):
    """
    Create a new session for a user.
    
    Args:
        request: Session creation request with user_id and optional session_id
        
    Returns:
        Session information
    """
    try:
        session_id = session_manager.create_session(
            user_id=request.user_id,
            session_id=request.session_id
        )
        
        # Get session data
        session_data = session_manager.get_session(session_id)
        if not session_data:
            raise HTTPException(status_code=500, detail="Failed to create session")
        
        return SessionResponse(
            session_id=session_id,
            user_id=request.user_id,
            created_at=session_data["created_at"],
            last_activity=session_data["last_activity"],
            message_count=len(session_data.get("conversation_history", []))
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str):
    """
    Get session information.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Session information
    """
    session_data = session_manager.get_session(session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return SessionResponse(
        session_id=session_id,
        user_id=session_data["user_id"],
        created_at=session_data["created_at"],
        last_activity=session_data["last_activity"],
        message_count=len(session_data.get("conversation_history", []))
    )

@app.get("/sessions/{session_id}/history", response_model=ConversationHistoryResponse)
async def get_conversation_history(session_id: str):
    """
    Get conversation history for a session.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Conversation history
    """
    session_data = session_manager.get_session(session_id)
    if not session_data:
        raise HTTPException(status_code=404, detail="Session not found")
    
    conversation_history = session_data.get("conversation_history", [])
    
    return ConversationHistoryResponse(
        session_id=session_id,
        messages=conversation_history,
        total_messages=len(conversation_history)
    )

@app.get("/users/{user_id}/sessions", response_model=List[SessionResponse])
async def get_user_sessions(user_id: str):
    """
    Get all sessions for a user.
    
    Args:
        user_id: User identifier
        
    Returns:
        List of user sessions
    """
    sessions = session_manager.get_user_sessions(user_id)
    
    return [
        SessionResponse(
            session_id=session["session_id"],
            user_id=user_id,
            created_at=session["created_at"],
            last_activity=session["last_activity"],
            message_count=len(session.get("conversation_history", []))
        )
        for session in sessions
    ]

@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a session.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Success message
    """
    success = session_manager.delete_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {"message": f"Session {session_id} deleted successfully"}

@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question to the LangGraph agent with session management.
    
    The agent will:
    1. Create or use existing session
    2. Analyze the question type
    3. Query PostgreSQL database if needed
    4. Search Qdrant vector store if needed
    5. Combine results and provide a comprehensive answer
    6. Save conversation to session
    """
    try:
        # Handle session management
        session_id = request.session_id
        if not session_id:
            if not request.user_id:
                raise HTTPException(status_code=400, detail="Either session_id or user_id must be provided")
            
            # Create new session
            session_id = session_manager.create_session(request.user_id)
        
        # Answer question using LangGraph agent with session
        answer = agent.answer_question(request.question, session_id)
        
        return QuestionResponse(
            answer=answer,
            question=request.question,
            session_id=session_id,
            status="success",
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/collections")
async def get_qdrant_collections():
    """Get available Qdrant collections."""
    try:
        if agent.qdrant_available:
            collections = agent.qdrant_client.get_collections()
            return {
                "collections": [col.name for col in collections.collections],
                "total": len(collections.collections)
            }
        else:
            return {"error": "Qdrant not available"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/tables")
async def get_postgres_tables():
    """Get available PostgreSQL tables."""
    try:
        if agent.db:
            tables = agent.db.get_usable_table_names()
            return {
                "tables": tables,
                "total": len(tables)
            }
        else:
            return {"error": "PostgreSQL not available"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/cleanup")
async def cleanup_old_sessions(days: int = 30):
    """
    Clean up old sessions.
    
    Args:
        days: Number of days to keep sessions (default: 30)
        
    Returns:
        Number of deleted sessions
    """
    try:
        deleted_count = session_manager.clean_old_sessions(days)
        return {
            "message": f"Cleaned up {deleted_count} old sessions",
            "deleted_count": deleted_count,
            "days_old": days
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/analytics/{session_id}")
async def get_session_analytics(session_id: str):
    """
    Get analytics for a session.
    
    Args:
        session_id: Session identifier
        
    Returns:
        Session analytics
    """
    try:
        # This would require additional implementation in SessionManager
        # For now, return basic session info
        session_data = session_manager.get_session(session_id)
        if not session_data:
            raise HTTPException(status_code=404, detail="Session not found")
        
        conversation_history = session_data.get("conversation_history", [])
        
        # Calculate basic analytics
        total_questions = len(conversation_history)
        avg_question_length = sum(len(msg.get("question", "")) for msg in conversation_history) / max(total_questions, 1)
        avg_answer_length = sum(len(msg.get("answer", "")) for msg in conversation_history) / max(total_questions, 1)
        
        return {
            "session_id": session_id,
            "total_questions": total_questions,
            "avg_question_length": round(avg_question_length, 2),
            "avg_answer_length": round(avg_answer_length, 2),
            "created_at": session_data["created_at"],
            "last_activity": session_data["last_activity"]
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)