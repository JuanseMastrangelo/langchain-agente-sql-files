# Qdrant + PostgreSQL LangGraph Agent

A modern AI application that combines PostgreSQL database queries with Qdrant vector search using LangGraph and LangSmith for comprehensive Q&A capabilities with persistent session management.

## Features

- **LangGraph Workflow**: Uses LangGraph for structured, stateful AI workflows
- **LangSmith Logging**: Comprehensive logging and tracing with LangSmith
- **Hybrid Search**: Combines PostgreSQL database queries with Qdrant vector search
- **Smart Question Analysis**: Automatically determines whether to query database, search documents, or both
- **Session Management**: Persistent conversation history and agent state per user session
- **Docker Support**: Easy deployment with PostgreSQL and Qdrant containers
- **File Upload Support**: Upload CSV/XLSX files for processing
- **API Endpoints**: RESTful API for integration with session management
- **Web Interface**: Gradio-based chat interface

## Architecture

The application uses a LangGraph workflow with the following nodes:

1. **Analyze Question**: Determines question type and required data sources
2. **Query Database**: Executes PostgreSQL queries using LangChain SQL agent
3. **Search Qdrant**: Performs vector search in Qdrant collections
4. **Generate Answer**: Combines results and generates comprehensive responses
5. **Save Session**: Persists conversation history and agent state

## Quick Start with Docker

### 1. Prerequisites

- Docker and Docker Compose installed
- OpenAI API key

### 2. Setup

```bash
# Clone the repository
git clone <repository-url>
cd <repository-name>

# Copy environment file
cp .env.example .env

# Edit .env with your OpenAI API key
nano .env
```

### 3. Start the Application

```bash
# Start with Docker containers and web interface
python start_with_docker.py --mode web

# Or start API server
python start_with_docker.py --mode api

# Check container status
python start_with_docker.py --status
```

## Installation (Manual)

1. Clone the repository:
```bash
git clone <repository-url>
cd <repository-name>
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your configuration
```

4. Start Docker containers:
```bash
docker-compose up -d
```

## Configuration

Create a `.env` file with the following variables:

```env
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key
MODEL_NAME=gpt-4
EMBEDDING_MODEL_NAME=text-embedding-ada-002

# PostgreSQL Configuration (Docker Container)
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=agent_sessions
POSTGRES_USER=agent_user
POSTGRES_PASSWORD=agent_password

# Qdrant Configuration (Docker Container)
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_API_KEY=your_qdrant_api_key  # Optional
QDRANT_URL=your_qdrant_url  # Optional
QDRANT_COLLECTION_NAME=your_collection

# LangSmith Configuration
LANGSMITH_API_KEY=your_langsmith_api_key  # Optional
LANGSMITH_PROJECT=qdrant-postgres-agent

# Application Configuration
UPLOADED_FILES_SQLDB_DIRECTORY=data/uploaded_files_sqldb.db
```

## Usage

### Web Interface

```bash
# Start with Docker
python start_with_docker.py --mode web

# Or manually
python src/app.py
```

The interface will be available at `http://localhost:7860`

### API Endpoints

```bash
# Start with Docker
python start_with_docker.py --mode api

# Or manually
python src/api.py
```

Available endpoints:

- `GET /health` - Check system health
- `POST /sessions` - Create a new session
- `GET /sessions/{session_id}` - Get session information
- `GET /sessions/{session_id}/history` - Get conversation history
- `GET /users/{user_id}/sessions` - Get all user sessions
- `DELETE /sessions/{session_id}` - Delete a session
- `POST /ask` - Ask a question (with session management)
- `GET /collections` - List Qdrant collections
- `GET /tables` - List PostgreSQL tables
- `POST /cleanup` - Clean up old sessions
- `GET /analytics/{session_id}` - Get session analytics

### Example API Usage

```python
import requests

# Create a session
response = requests.post("http://localhost:8000/sessions", json={
    "user_id": "user123"
})
session_id = response.json()["session_id"]

# Ask a question
response = requests.post("http://localhost:8000/ask", json={
    "question": "What are the total sales for this month?",
    "session_id": session_id
})

print(response.json())
```

### Docker Management

```bash
# Start containers
python start_with_docker.py --start-containers

# Stop containers
python start_with_docker.py --stop-containers

# Check status
python start_with_docker.py --status

# Run without Docker (assumes services are running)
python start_with_docker.py --no-docker --mode api
```

## Session Management

The application now supports persistent session management:

### Session Features

- **Persistent Conversations**: All conversations are stored in PostgreSQL
- **User Sessions**: Multiple sessions per user
- **Analytics**: Track usage patterns and performance
- **Automatic Cleanup**: Old sessions are automatically cleaned up
- **State Persistence**: Agent state is maintained across requests

### Session API Examples

```python
# Create a session
session = requests.post("http://localhost:8000/sessions", json={
    "user_id": "user123"
}).json()

# Ask questions with session
for question in ["What is the weather?", "How do I reset my password?"]:
    response = requests.post("http://localhost:8000/ask", json={
        "question": question,
        "session_id": session["session_id"]
    })

# Get conversation history
history = requests.get(f"http://localhost:8000/sessions/{session['session_id']}/history").json()

# Get analytics
analytics = requests.get(f"http://localhost:8000/analytics/{session['session_id']}").json()
```

## File Upload

The application supports uploading CSV and XLSX files:

1. Use the upload button in the web interface
2. Files are automatically processed and stored in the database
3. The agent can then query both the uploaded data and existing documents

## Logging and Monitoring

The application uses LangSmith for comprehensive logging:

- All LangGraph workflow steps are traced
- Database queries and Qdrant searches are logged
- Performance metrics and error tracking
- Session analytics and usage patterns
- Access logs at [LangSmith Dashboard](https://smith.langchain.com)

## Development

### Project Structure

```
├── docker-compose.yml          # Docker containers configuration
├── init-scripts/               # Database initialization scripts
│   └── 01-init-sessions.sql   # Session management schema
├── src/
│   ├── app.py                 # Gradio web interface
│   ├── api.py                 # FastAPI endpoints
│   └── utils/
│       ├── load_config.py     # Configuration management
│       ├── chatbot.py         # Chat interface logic
│       ├── upload_file.py     # File processing
│       ├── langgraph_agent.py # Main LangGraph agent
│       ├── session_manager.py # Session management
│       └── ui_settings.py     # UI configuration
├── start_with_docker.py       # Docker startup script
├── example_api_usage.py       # API usage examples
└── test_langgraph_agent.py    # Test suite
```

### Adding New Features

1. **New Data Sources**: Add new nodes to the LangGraph workflow
2. **Custom Prompts**: Modify prompts in `langgraph_agent.py`
3. **Additional Tools**: Extend the agent with new LangChain tools
4. **Session Extensions**: Add new fields to session management

## Troubleshooting

### Common Issues

1. **Docker Not Running**: Ensure Docker and Docker Compose are installed and running
2. **Database Connection**: Check if PostgreSQL container is running and accessible
3. **Qdrant Connection**: Verify Qdrant container is running on port 6333
4. **OpenAI API**: Check API key and rate limits
5. **LangSmith**: Optional but recommended for debugging

### Debug Mode

Enable debug logging by setting environment variables:

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_PROJECT=qdrant-postgres-agent
```

### Container Logs

```bash
# Check PostgreSQL logs
docker logs qdrant-postgres-agent-db

# Check Qdrant logs
docker logs qdrant-postgres-agent-vector

# Check all container status
docker-compose ps
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.