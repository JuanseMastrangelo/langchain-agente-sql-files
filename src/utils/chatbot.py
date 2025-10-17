import os
from typing import List, Tuple
from utils.load_config import LoadConfig
from utils.langgraph_agent import LangGraphQdrantPostgresAgent
import langsmith

# Configure LangSmith for logging
langsmith.set_tracing_project_name("qdrant-postgres-chatbot")

APPCFG = LoadConfig()


class ChatBot:
    """
    A ChatBot class that uses LangGraph and LangSmith for Q&A with Qdrant and PostgreSQL.
    """
    @staticmethod
    def respond(chatbot: List, message: str) -> Tuple:
        """
        Respond to a message using the LangGraph agent with Qdrant and PostgreSQL.

        Args:
            chatbot (List): A list representing the chatbot's conversation history.
            message (str): The user's input message to the chatbot.

        Returns:
            Tuple[str, List]: A tuple containing an empty string and the updated chatbot conversation list.
        """
        try:
            # Initialize LangGraph agent
            agent = LangGraphQdrantPostgresAgent(APPCFG)
            print("🔗 LangGraph Agent initialized with PostgreSQL + Qdrant")
            
            # Answer question using LangGraph approach
            response = agent.answer_question(message)
            
            # Add to conversation
            chatbot.append((message, response))
            return "", chatbot
            
        except Exception as e:
            error_msg = f"Error with LangGraph agent: {str(e)}. Please check your database and Qdrant connections."
            chatbot.append((message, error_msg))
            return "", chatbot
