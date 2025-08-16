#!/usr/bin/env python3
"""
Startup script for the Qdrant + PostgreSQL LangGraph Agent
"""

import os
import sys
import argparse
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def check_environment():
    """Check if required environment variables are set."""
    required_vars = [
        'OPENAI_API_KEY',
        'POSTGRES_HOST',
        'POSTGRES_DB',
        'POSTGRES_USER',
        'POSTGRES_PASSWORD'
    ]
    
    missing_vars = []
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        print("❌ Missing required environment variables:")
        for var in missing_vars:
            print(f"  - {var}")
        print("\nPlease set these variables in your .env file")
        return False
    
    print("✅ Environment variables check passed")
    return True

def run_web_interface():
    """Run the Gradio web interface."""
    print("🚀 Starting Gradio web interface...")
    try:
        from src.app import demo
        demo.launch(share=False, server_name="0.0.0.0", server_port=7860)
    except Exception as e:
        print(f"❌ Error starting web interface: {e}")
        return False

def run_api_server():
    """Run the FastAPI server."""
    print("🚀 Starting FastAPI server...")
    try:
        import uvicorn
        uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)
    except Exception as e:
        print(f"❌ Error starting API server: {e}")
        return False

def run_tests():
    """Run the test suite."""
    print("🧪 Running tests...")
    try:
        import subprocess
        result = subprocess.run([sys.executable, "test_langgraph_agent.py"], 
                              capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Qdrant + PostgreSQL LangGraph Agent")
    parser.add_argument("--mode", choices=["web", "api", "test"], default="web",
                       help="Mode to run the application in")
    parser.add_argument("--check-env", action="store_true",
                       help="Check environment variables and exit")
    
    args = parser.parse_args()
    
    print("🔧 Qdrant + PostgreSQL LangGraph Agent")
    print("=" * 50)
    
    # Check environment if requested
    if args.check_env:
        if check_environment():
            print("✅ Environment is properly configured")
            return 0
        else:
            return 1
    
    # Always check environment before running
    if not check_environment():
        return 1
    
    # Run based on mode
    if args.mode == "web":
        return 0 if run_web_interface() else 1
    elif args.mode == "api":
        return 0 if run_api_server() else 1
    elif args.mode == "test":
        return 0 if run_tests() else 1

if __name__ == "__main__":
    sys.exit(main())