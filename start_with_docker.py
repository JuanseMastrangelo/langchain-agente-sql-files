#!/usr/bin/env python3
"""
Startup script for the Qdrant + PostgreSQL LangGraph Agent with Docker support
"""

import os
import sys
import argparse
import subprocess
import time
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def check_docker():
    """Check if Docker is available."""
    try:
        result = subprocess.run(['docker', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Docker is available")
            return True
        else:
            print("❌ Docker is not available")
            return False
    except FileNotFoundError:
        print("❌ Docker is not installed")
        return False

def check_docker_compose():
    """Check if Docker Compose is available."""
    try:
        result = subprocess.run(['docker-compose', '--version'], capture_output=True, text=True)
        if result.returncode == 0:
            print("✅ Docker Compose is available")
            return True
        else:
            print("❌ Docker Compose is not available")
            return False
    except FileNotFoundError:
        print("❌ Docker Compose is not installed")
        return False

def start_containers():
    """Start PostgreSQL and Qdrant containers."""
    print("🚀 Starting Docker containers...")
    
    try:
        # Start containers in background
        result = subprocess.run([
            'docker-compose', 'up', '-d'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Containers started successfully")
            return True
        else:
            print(f"❌ Error starting containers: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error starting containers: {e}")
        return False

def stop_containers():
    """Stop PostgreSQL and Qdrant containers."""
    print("🛑 Stopping Docker containers...")
    
    try:
        result = subprocess.run([
            'docker-compose', 'down'
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Containers stopped successfully")
            return True
        else:
            print(f"❌ Error stopping containers: {result.stderr}")
            return False
            
    except Exception as e:
        print(f"❌ Error stopping containers: {e}")
        return False

def wait_for_postgres():
    """Wait for PostgreSQL to be ready."""
    print("⏳ Waiting for PostgreSQL to be ready...")
    
    max_attempts = 30
    attempt = 0
    
    while attempt < max_attempts:
        try:
            # Try to connect to PostgreSQL
            result = subprocess.run([
                'docker', 'exec', 'qdrant-postgres-agent-db',
                'pg_isready', '-U', 'agent_user', '-d', 'agent_sessions'
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                print("✅ PostgreSQL is ready")
                return True
                
        except Exception:
            pass
        
        attempt += 1
        time.sleep(2)
        print(f"  Attempt {attempt}/{max_attempts}...")
    
    print("❌ PostgreSQL failed to start within timeout")
    return False

def wait_for_qdrant():
    """Wait for Qdrant to be ready."""
    print("⏳ Waiting for Qdrant to be ready...")
    
    max_attempts = 30
    attempt = 0
    
    while attempt < max_attempts:
        try:
            response = requests.get('http://localhost:6333/health', timeout=5)
            if response.status_code == 200:
                print("✅ Qdrant is ready")
                return True
        except Exception:
            pass
        
        attempt += 1
        time.sleep(2)
        print(f"  Attempt {attempt}/{max_attempts}...")
    
    print("❌ Qdrant failed to start within timeout")
    return False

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
        result = subprocess.run([sys.executable, "test_langgraph_agent.py"], 
                              capture_output=True, text=True)
        print(result.stdout)
        if result.stderr:
            print("Errors:", result.stderr)
        return result.returncode == 0
    except Exception as e:
        print(f"❌ Error running tests: {e}")
        return False

def show_status():
    """Show the status of containers and services."""
    print("📊 Container Status:")
    
    try:
        result = subprocess.run(['docker-compose', 'ps'], capture_output=True, text=True)
        print(result.stdout)
    except Exception as e:
        print(f"Error getting container status: {e}")

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Qdrant + PostgreSQL LangGraph Agent with Docker")
    parser.add_argument("--mode", choices=["web", "api", "test"], default="web",
                       help="Mode to run the application in")
    parser.add_argument("--check-env", action="store_true",
                       help="Check environment variables and exit")
    parser.add_argument("--start-containers", action="store_true",
                       help="Start Docker containers")
    parser.add_argument("--stop-containers", action="store_true",
                       help="Stop Docker containers")
    parser.add_argument("--status", action="store_true",
                       help="Show container status")
    parser.add_argument("--no-docker", action="store_true",
                       help="Run without Docker (assumes services are running)")
    
    args = parser.parse_args()
    
    print("🔧 Qdrant + PostgreSQL LangGraph Agent with Docker")
    print("=" * 60)
    
    # Check environment if requested
    if args.check_env:
        if check_environment():
            print("✅ Environment is properly configured")
            return 0
        else:
            return 1
    
    # Show status if requested
    if args.status:
        show_status()
        return 0
    
    # Stop containers if requested
    if args.stop_containers:
        return 0 if stop_containers() else 1
    
    # Start containers if requested or if not running in no-docker mode
    if args.start_containers or not args.no_docker:
        if not check_docker():
            print("❌ Docker is required but not available")
            return 1
        
        if not check_docker_compose():
            print("❌ Docker Compose is required but not available")
            return 1
        
        if not start_containers():
            print("❌ Failed to start containers")
            return 1
        
        # Wait for services to be ready
        if not wait_for_postgres():
            print("❌ PostgreSQL failed to start")
            return 1
        
        if not wait_for_qdrant():
            print("❌ Qdrant failed to start")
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