from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from utils.load_config import LoadConfig
from utils.langgraph_agent import LangGraphQdrantPostgresAgent
import langsmith

# Configure LangSmith for logging
langsmith.set_tracing_project_name("qdrant-postgres-api")

app = FastAPI(
    title="Qdrant + PostgreSQL LangGraph Agent API",
    description="API for querying both PostgreSQL database and Qdrant vector store using LangGraph",
    version="1.0.0"
)

# Load configuration
config = LoadConfig()

# Initialize the agent
agent = LangGraphQdrantPostgresAgent(config)

class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    answer: str
    question: str
    status: str

class HealthResponse(BaseModel):
    status: str
    postgres_available: bool
    qdrant_available: bool

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check the health status of the agent and its connections."""
    return HealthResponse(
        status="healthy",
        postgres_available=agent.db is not None,
        qdrant_available=agent.qdrant_available
    )

@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """
    Ask a question to the LangGraph agent.
    
    The agent will:
    1. Analyze the question type
    2. Query PostgreSQL database if needed
    3. Search Qdrant vector store if needed
    4. Combine results and provide a comprehensive answer
    """
    try:
        answer = agent.answer_question(request.question)
        return QuestionResponse(
            answer=answer,
            question=request.question,
            status="success"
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)