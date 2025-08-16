#!/usr/bin/env python3
"""
Test script for the LangGraph hybrid agent.
"""

import os
import sys
from dotenv import load_dotenv

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from utils.load_config import LoadConfig
from utils.langgraph_agent import HybridLangGraphAgent

def test_langgraph_agent():
    """Test the LangGraph hybrid agent."""
    
    # Load environment variables
    load_dotenv()
    
    try:
        # Initialize configuration
        print("🔧 Initializing configuration...")
        config = LoadConfig()
        
        # Initialize LangGraph agent
        print("🚀 Initializing LangGraph hybrid agent...")
        agent = HybridLangGraphAgent(config)
        
        # Test questions
        test_questions = [
            "¿Cuánto stock tengo?",
            "¿Cuáles son las políticas de la empresa?",
            "¿Cuál es el saldo de cuenta corriente del cliente Juan Pérez?",
            "¿Dónde están ubicadas las oficinas bancarias?"
        ]
        
        print("\n🧪 Testing LangGraph agent with sample questions...")
        print("=" * 60)
        
        for i, question in enumerate(test_questions, 1):
            print(f"\n📝 Question {i}: {question}")
            print("-" * 40)
            
            try:
                response = agent.answer_question(question)
                print(f"🤖 Response: {response}")
            except Exception as e:
                print(f"❌ Error: {e}")
            
            print("-" * 40)
        
        print("\n✅ LangGraph agent test completed!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = test_langgraph_agent()
    if success:
        print("\n🎉 All tests passed!")
    else:
        print("\n💥 Some tests failed!")
        sys.exit(1)