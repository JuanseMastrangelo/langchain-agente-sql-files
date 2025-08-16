#!/usr/bin/env python3
"""
Test script for the LangGraph Qdrant + PostgreSQL Agent
"""

import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add src to path
sys.path.append('src')

from utils.load_config import LoadConfig
from utils.langgraph_agent import LangGraphQdrantPostgresAgent

def test_agent_initialization():
    """Test that the agent can be initialized properly."""
    print("🧪 Testing agent initialization...")
    
    try:
        config = LoadConfig()
        agent = LangGraphQdrantPostgresAgent(config)
        print("✅ Agent initialized successfully")
        return agent
    except Exception as e:
        print(f"❌ Failed to initialize agent: {e}")
        return None

def test_question_analysis(agent):
    """Test question analysis functionality."""
    print("\n🧪 Testing question analysis...")
    
    test_questions = [
        "What are the total sales for this month?",
        "How do I reset my password?",
        "Show me all customers from New York",
        "What is the company policy on vacation days?"
    ]
    
    for question in test_questions:
        try:
            # Initialize state
            state = {
                "messages": [],
                "question": question,
                "sql_results": "",
                "qdrant_results": "",
                "final_answer": "",
                "question_type": {}
            }
            
            # Test question analysis
            result = agent.analyze_question_type(state)
            question_type = result["question_type"]
            
            print(f"Question: {question}")
            print(f"  - Needs DB: {question_type['needs_database']}")
            print(f"  - Needs Docs: {question_type['needs_documents']}")
            
        except Exception as e:
            print(f"❌ Error analyzing question '{question}': {e}")

def test_connections(agent):
    """Test database and Qdrant connections."""
    print("\n🧪 Testing connections...")
    
    # Test PostgreSQL connection
    if agent.db:
        print("✅ PostgreSQL connection available")
        try:
            tables = agent.db.get_usable_table_names()
            print(f"  - Available tables: {len(tables)}")
        except Exception as e:
            print(f"  - Error getting tables: {e}")
    else:
        print("❌ PostgreSQL connection not available")
    
    # Test Qdrant connection
    if agent.qdrant_available:
        print("✅ Qdrant connection available")
        try:
            collections = agent.qdrant_client.get_collections()
            print(f"  - Available collections: {len(collections.collections)}")
        except Exception as e:
            print(f"  - Error getting collections: {e}")
    else:
        print("❌ Qdrant connection not available")

def main():
    """Run all tests."""
    print("🚀 Starting LangGraph Agent Tests\n")
    
    # Test initialization
    agent = test_agent_initialization()
    if not agent:
        print("❌ Cannot continue tests without agent initialization")
        return
    
    # Test connections
    test_connections(agent)
    
    # Test question analysis
    test_question_analysis(agent)
    
    print("\n✅ All tests completed!")

if __name__ == "__main__":
    main()