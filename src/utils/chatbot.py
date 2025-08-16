import os
from typing import List, Tuple
from utils.load_config import LoadConfig
from utils.langgraph_agent import HybridLangGraphAgent
import langchain
langchain.debug = True

APPCFG = LoadConfig()


class ChatBot:
    """
    A ChatBot class that uses LangGraph-based hybrid agent for Q&A with PostgreSQL and Qdrant.
    """
    @staticmethod
    def respond(chatbot: List, message: str, chat_type: str, app_functionality: str) -> Tuple:
        """
        Respond to a message using the LangGraph hybrid agent.

        Args:
            chatbot (List): A list representing the chatbot's conversation history.
            message (str): The user's input message to the chatbot.
            chat_type (str): Describes the type of the chat (currently only supports hybrid).
            app_functionality (str): Identifies the functionality for which the chatbot is being used.

        Returns:
            Tuple[str, List]: A tuple containing an empty string and the updated chatbot conversation list.
        """
        if app_functionality == "Chat":
            if chat_type == "Hybrid Q&A (SQL + Qdrant)":
                try:
                    # Initialize LangGraph hybrid agent
                    hybrid_agent = HybridLangGraphAgent(APPCFG)
                    print("🔗 LangGraph Hybrid Agent initialized with PostgreSQL + Qdrant")
                    
                    # Answer question using LangGraph workflow
                    response = hybrid_agent.answer_question(message)
                    
                except Exception as e:
                    chatbot.append(
                        (message, f"Error with LangGraph hybrid agent: {str(e)}. Please check your database and Qdrant connections."))
                    return "", chatbot
            else:
                # For other chat types, use the hybrid agent as default
                try:
                    hybrid_agent = HybridLangGraphAgent(APPCFG)
                    print("🔗 LangGraph Hybrid Agent initialized with PostgreSQL + Qdrant")
                    
                    response = hybrid_agent.answer_question(message)
                    
                except Exception as e:
                    chatbot.append(
                        (message, f"Error with LangGraph hybrid agent: {str(e)}. Please check your database and Qdrant connections."))
                    return "", chatbot

            # Add the response to the chatbot
            chatbot.append((message, response))
            return "", chatbot
        else:
            pass
