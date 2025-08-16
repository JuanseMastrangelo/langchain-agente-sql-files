import json
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import SQLAlchemyError
import logging

logger = logging.getLogger(__name__)

class SessionManager:
    """
    Manages user sessions and agent state using PostgreSQL container.
    """
    
    def __init__(self, db_url: str):
        """
        Initialize the session manager.
        
        Args:
            db_url: PostgreSQL connection string
        """
        self.engine = create_engine(db_url)
        self.Session = sessionmaker(bind=self.engine)
        self._ensure_tables()
    
    def _ensure_tables(self):
        """Ensure all required tables exist."""
        try:
            with self.engine.connect() as conn:
                # Check if tables exist
                result = conn.execute(text("""
                    SELECT EXISTS (
                        SELECT FROM information_schema.tables 
                        WHERE table_name = 'user_sessions'
                    );
                """))
                if not result.scalar():
                    logger.warning("user_sessions table not found. Please run the database initialization script.")
        except Exception as e:
            logger.error(f"Error checking tables: {e}")
    
    def create_session(self, user_id: str, session_id: Optional[str] = None) -> str:
        """
        Create a new session for a user.
        
        Args:
            user_id: User identifier
            session_id: Optional custom session ID
            
        Returns:
            Session ID
        """
        if not session_id:
            session_id = str(uuid.uuid4())
        
        try:
            with self.Session() as session:
                # Check if session already exists
                result = session.execute(text("""
                    SELECT session_id FROM user_sessions 
                    WHERE session_id = :session_id
                """), {"session_id": session_id})
                
                if result.fetchone():
                    logger.warning(f"Session {session_id} already exists")
                    return session_id
                
                # Create new session
                session.execute(text("""
                    INSERT INTO user_sessions (session_id, user_id, conversation_history, agent_state, metadata)
                    VALUES (:session_id, :user_id, '[]'::jsonb, '{}'::jsonb, '{}'::jsonb)
                """), {
                    "session_id": session_id,
                    "user_id": user_id
                })
                
                session.commit()
                logger.info(f"Created session {session_id} for user {user_id}")
                return session_id
                
        except SQLAlchemyError as e:
            logger.error(f"Error creating session: {e}")
            raise
    
    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Get session data.
        
        Args:
            session_id: Session identifier
            
        Returns:
            Session data or None if not found
        """
        try:
            with self.Session() as session:
                result = session.execute(text("""
                    SELECT session_id, user_id, created_at, last_activity, 
                           conversation_history, agent_state, metadata
                    FROM user_sessions 
                    WHERE session_id = :session_id
                """), {"session_id": session_id})
                
                row = result.fetchone()
                if row:
                    return {
                        "session_id": row[0],
                        "user_id": row[1],
                        "created_at": row[2].isoformat() if row[2] else None,
                        "last_activity": row[3].isoformat() if row[3] else None,
                        "conversation_history": row[4] if row[4] else [],
                        "agent_state": row[5] if row[5] else {},
                        "metadata": row[6] if row[6] else {}
                    }
                return None
                
        except SQLAlchemyError as e:
            logger.error(f"Error getting session: {e}")
            return None
    
    def update_conversation_history(self, session_id: str, messages: List[Dict[str, Any]]) -> bool:
        """
        Update conversation history for a session.
        
        Args:
            session_id: Session identifier
            messages: List of conversation messages
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with self.Session() as session:
                session.execute(text("""
                    UPDATE user_sessions 
                    SET conversation_history = :messages::jsonb,
                        last_activity = CURRENT_TIMESTAMP
                    WHERE session_id = :session_id
                """), {
                    "session_id": session_id,
                    "messages": json.dumps(messages)
                })
                
                session.commit()
                logger.info(f"Updated conversation history for session {session_id}")
                return True
                
        except SQLAlchemyError as e:
            logger.error(f"Error updating conversation history: {e}")
            return False
    
    def update_agent_state(self, session_id: str, agent_state: Dict[str, Any]) -> bool:
        """
        Update agent state for a session.
        
        Args:
            session_id: Session identifier
            agent_state: Agent state data
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with self.Session() as session:
                session.execute(text("""
                    UPDATE user_sessions 
                    SET agent_state = :agent_state::jsonb,
                        last_activity = CURRENT_TIMESTAMP
                    WHERE session_id = :session_id
                """), {
                    "session_id": session_id,
                    "agent_state": json.dumps(agent_state)
                })
                
                session.commit()
                logger.info(f"Updated agent state for session {session_id}")
                return True
                
        except SQLAlchemyError as e:
            logger.error(f"Error updating agent state: {e}")
            return False
    
    def add_message(self, session_id: str, message: Dict[str, Any]) -> bool:
        """
        Add a message to the conversation history.
        
        Args:
            session_id: Session identifier
            message: Message to add
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get current conversation history
            session_data = self.get_session(session_id)
            if not session_data:
                return False
            
            conversation_history = session_data.get("conversation_history", [])
            conversation_history.append({
                **message,
                "timestamp": datetime.now().isoformat()
            })
            
            return self.update_conversation_history(session_id, conversation_history)
            
        except Exception as e:
            logger.error(f"Error adding message: {e}")
            return False
    
    def get_user_sessions(self, user_id: str) -> List[Dict[str, Any]]:
        """
        Get all sessions for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            List of session data
        """
        try:
            with self.Session() as session:
                result = session.execute(text("""
                    SELECT session_id, created_at, last_activity, 
                           conversation_history, metadata
                    FROM user_sessions 
                    WHERE user_id = :user_id
                    ORDER BY last_activity DESC
                """), {"user_id": user_id})
                
                sessions = []
                for row in result.fetchall():
                    sessions.append({
                        "session_id": row[0],
                        "created_at": row[1].isoformat() if row[1] else None,
                        "last_activity": row[2].isoformat() if row[2] else None,
                        "conversation_history": row[3] if row[3] else [],
                        "metadata": row[4] if row[4] else {}
                    })
                
                return sessions
                
        except SQLAlchemyError as e:
            logger.error(f"Error getting user sessions: {e}")
            return []
    
    def delete_session(self, session_id: str) -> bool:
        """
        Delete a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with self.Session() as session:
                session.execute(text("""
                    DELETE FROM user_sessions 
                    WHERE session_id = :session_id
                """), {"session_id": session_id})
                
                session.commit()
                logger.info(f"Deleted session {session_id}")
                return True
                
        except SQLAlchemyError as e:
            logger.error(f"Error deleting session: {e}")
            return False
    
    def clean_old_sessions(self, days: int = 30) -> int:
        """
        Clean sessions older than specified days.
        
        Args:
            days: Number of days to keep sessions
            
        Returns:
            Number of deleted sessions
        """
        try:
            with self.Session() as session:
                result = session.execute(text("""
                    DELETE FROM user_sessions 
                    WHERE last_activity < CURRENT_TIMESTAMP - INTERVAL ':days days'
                """), {"days": days})
                
                session.commit()
                deleted_count = result.rowcount
                logger.info(f"Cleaned {deleted_count} old sessions")
                return deleted_count
                
        except SQLAlchemyError as e:
            logger.error(f"Error cleaning old sessions: {e}")
            return 0
    
    def log_analytics_event(self, session_id: str, event_type: str, event_data: Dict[str, Any] = None) -> bool:
        """
        Log an analytics event for a session.
        
        Args:
            session_id: Session identifier
            event_type: Type of event
            event_data: Additional event data
            
        Returns:
            True if successful, False otherwise
        """
        try:
            with self.Session() as session:
                session.execute(text("""
                    INSERT INTO session_analytics (session_id, event_type, event_data)
                    VALUES (:session_id, :event_type, :event_data::jsonb)
                """), {
                    "session_id": session_id,
                    "event_type": event_type,
                    "event_data": json.dumps(event_data or {})
                })
                
                session.commit()
                return True
                
        except SQLAlchemyError as e:
            logger.error(f"Error logging analytics event: {e}")
            return False