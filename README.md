# Qdrant + PostgreSQL LangGraph Agent

A modern AI application that combines PostgreSQL database queries with Qdrant vector search using LangGraph and LangSmith for comprehensive Q&A capabilities.

## Features

- **LangGraph Workflow**: Uses LangGraph for structured, stateful AI workflows
- **LangSmith Logging**: Comprehensive logging and tracing with LangSmith
- **Hybrid Search**: Combines PostgreSQL database queries with Qdrant vector search
- **Smart Question Analysis**: Automatically determines whether to query database, search documents, or both
- **File Upload Support**: Upload CSV/XLSX files for processing
- **API Endpoints**: RESTful API for integration
- **Web Interface**: Gradio-based chat interface

## Architecture

The application uses a LangGraph workflow with the following nodes:

1. **Analyze Question**: Determines question type and required data sources
2. **Query Database**: Executes PostgreSQL queries using LangChain SQL agent
3. **Search Qdrant**: Performs vector search in Qdrant collections
4. **Generate Answer**: Combines results and generates comprehensive responses

## Installation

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

## Configuration

Create a `.env` file with the following variables:

```env
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key
MODEL_NAME=gpt-4
EMBEDDING_MODEL_NAME=text-embedding-ada-002

# PostgreSQL Configuration
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=your_database
POSTGRES_USER=your_username
POSTGRES_PASSWORD=your_password

# Qdrant Configuration
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_API_KEY=your_qdrant_api_key  # Optional
QDRANT_URL=your_qdrant_url  # Optional
QDRANT_COLLECTION_NAME=your_collection

# LangSmith Configuration
LANGSMITH_API_KEY=your_langsmith_api_key  # Optional
LANGSMITH_PROJECT=qdrant-postgres-agent
```

## Usage

### Web Interface

Run the Gradio web interface:

```bash
python src/app.py
```

The interface will be available at `http://localhost:7860`

### API Endpoints

Run the FastAPI server:

```bash
python src/api.py
```

Available endpoints:

- `GET /health` - Check system health
- `POST /ask` - Ask a question
- `GET /collections` - List Qdrant collections
- `GET /tables` - List PostgreSQL tables

### Example API Usage

```python
import requests

# Ask a question
response = requests.post("http://localhost:8000/ask", json={
    "question": "What are the total sales for this month?"
})

print(response.json())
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
- Access logs at [LangSmith Dashboard](https://smith.langchain.com)

## Development

### Project Structure

```
src/
├── app.py              # Gradio web interface
├── api.py              # FastAPI endpoints
└── utils/
    ├── load_config.py  # Configuration management
    ├── chatbot.py      # Chat interface logic
    ├── upload_file.py  # File processing
    ├── langgraph_agent.py  # Main LangGraph agent
    └── ui_settings.py  # UI configuration
```

### Adding New Features

1. **New Data Sources**: Add new nodes to the LangGraph workflow
2. **Custom Prompts**: Modify prompts in `langgraph_agent.py`
3. **Additional Tools**: Extend the agent with new LangChain tools

## Troubleshooting

### Common Issues

1. **Database Connection**: Ensure PostgreSQL is running and credentials are correct
2. **Qdrant Connection**: Verify Qdrant server is accessible
3. **OpenAI API**: Check API key and rate limits
4. **LangSmith**: Optional but recommended for debugging

### Debug Mode

Enable debug logging by setting environment variables:

```bash
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_PROJECT=qdrant-postgres-agent
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.