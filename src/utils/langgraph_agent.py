import os
from typing import List, Dict, Any, Optional, TypedDict, Annotated
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from sqlalchemy import create_engine
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolExecutor
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
import json

# Configure LangSmith for logging
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "hybrid-qa-agent"

class AgentState(TypedDict):
    """State for the hybrid agent workflow."""
    question: str
    question_type: Dict[str, bool]
    sql_results: str
    qdrant_results: List[Dict]
    final_answer: str
    error: Optional[str]

class HybridLangGraphAgent:
    """
    Hybrid Q&A Agent using LangGraph that combines PostgreSQL database queries 
    with Qdrant vector search to answer complex business questions.
    """
    
    def __init__(self, config):
        """
        Initialize the hybrid agent with configuration.
        
        Args:
            config: Configuration object containing database and Qdrant settings
        """
        self.config = config
        self.qdrant_available = False
        self.setup_connections()
        self.setup_tools()
        self.setup_graph()
        
    def setup_connections(self):
        """Setup database and Qdrant connections."""
        # PostgreSQL connection
        try:
            self.db = SQLDatabase.from_uri(self.config.postgres_connection_string)
            print("✅ Conexión a PostgreSQL establecida")
        except Exception as e:
            print(f"❌ Error conectando a PostgreSQL: {e}")
            self.db = None
        
        # Qdrant connection
        try:
            if self.config.qdrant_api_key:
                self.qdrant_client = QdrantClient(
                    url=self.config.qdrant_url,
                    api_key=self.config.qdrant_api_key,
                    timeout=15.0
                )
            else:
                self.qdrant_client = QdrantClient(
                    host=self.config.qdrant_host,
                    port=int(self.config.qdrant_port),
                    timeout=15.0
                )
            
            # Test connection
            collections = self.qdrant_client.get_collections()
            self.qdrant_available = True
            print(f"✅ Conexión a Qdrant establecida. Colecciones disponibles: {len(collections.collections)}")
            
        except Exception as e:
            print(f"⚠️ Qdrant no disponible: {e}")
            self.qdrant_available = False
            self.qdrant_client = None
            
        # SQL Agent for database queries
        if self.db:
            try:
                self.sql_agent = create_sql_agent(
                    self.config.langchain_llm,
                    db=self.db,
                    agent_type="openai-tools",
                    verbose=True,
                    prefix=self.config.sql_agent_system_prompt,
                    max_iterations=10,
                    early_stopping_method="generate",
                    handle_parsing_errors=True
                )
                print("✅ Agente SQL inicializado")
            except Exception as e:
                print(f"❌ Error inicializando agente SQL: {e}")
                self.sql_agent = None
        else:
            self.sql_agent = None
    
    def setup_tools(self):
        """Setup tools for the LangGraph agent."""
        
        @tool
        def analyze_question_type(question: str) -> Dict[str, bool]:
            """Analyze the type of question to determine which sources to use."""
            question_lower = question.lower()
            
            # Keywords that suggest database queries
            db_keywords = [
                'stock', 'balance', 'transaction', 'client', 'user', 'asset',
                'cuenta corriente', 'saldo', 'transaccion', 'cliente', 'usuario', 'activo',
                'count', 'sum', 'average', 'total', 'list', 'show', 'find',
                'contar', 'sumar', 'promedio', 'total', 'listar', 'mostrar', 'encontrar'
            ]
            
            # Keywords that suggest document search
            doc_keywords = [
                'policy', 'procedure', 'guideline', 'rule', 'regulation', 'document',
                'politica', 'procedimiento', 'guia', 'regla', 'regulacion', 'documento',
                'how to', 'what is', 'explain', 'describe', 'define',
                'como', 'que es', 'explicar', 'describir', 'definir',
                'banco', 'bancos', 'distancia', 'distancias', 'peatonales', 'cordoba',
                'oficina', 'ubicacion', 'direccion'
            ]
            
            needs_db = any(keyword in question_lower for keyword in db_keywords)
            needs_docs = any(keyword in question_lower for keyword in doc_keywords)
            
            # If no specific keywords, assume both might be needed
            if not needs_db and not needs_docs:
                needs_db = True
                needs_docs = True
                
            return {
                'needs_database': needs_db,
                'needs_documents': needs_docs
            }
        
        @tool
        def query_database(question: str) -> str:
            """Query the PostgreSQL database using the SQL agent."""
            if not self.sql_agent:
                return "Error: Base de datos no disponible"
                
            try:
                result = self.sql_agent.invoke({"input": question})
                return result["output"]
            except Exception as e:
                print(f"Error querying database: {e}")
                return f"Error accessing database: {str(e)}"
        
        @tool
        def search_qdrant(query: str, limit: int = 5) -> List[Dict]:
            """Search Qdrant for relevant documents."""
            if not self.qdrant_available or not self.qdrant_client:
                print("⚠️ Qdrant no disponible para búsqueda")
                return []
                
            try:
                # Create embeddings for the query
                query_embedding = self.config.openai_client.embeddings.create(
                    input=query,
                    model=self.config.embedding_model_name
                ).data[0].embedding
                
                # Search in Qdrant
                search_result = self.qdrant_client.search(
                    collection_name=self.config.qdrant_collection_name,
                    query_vector=query_embedding,
                    limit=limit
                )
                
                # Format results and remove duplicates
                documents = []
                seen_contents = set()
                
                for result in search_result:
                    content = result.payload.get('content', '').strip()
                    
                    # Skip if content is too similar to already seen content
                    if self._is_duplicate_content(content, seen_contents):
                        continue
                        
                    doc = {
                        'content': content,
                        'metadata': result.payload.get('metadata', {}),
                        'score': result.score
                    }
                    documents.append(doc)
                    seen_contents.add(content[:100])  # Store first 100 chars as fingerprint
                    
                return documents
                
            except Exception as e:
                print(f"Error searching Qdrant: {e}")
                return []
        
        @tool
        def generate_final_answer(question: str, sql_results: str, qdrant_results: List[Dict]) -> str:
            """Generate the final answer combining SQL and Qdrant results."""
            try:
                # Format Qdrant results
                qdrant_text = ""
                if qdrant_results:
                    qdrant_text = "Información de documentos:\n"
                    for i, doc in enumerate(qdrant_results, 1):
                        content = doc['content'].strip()
                        if len(content) > 500:
                            content = content[:500] + "..."
                        
                        qdrant_text += f"{i}. {content}\n"
                        
                        if doc['metadata'] and 'source' in doc['metadata']:
                            qdrant_text += f"   Fuente: {doc['metadata'].get('source', 'N/A')}\n"
                else:
                    qdrant_text = "No se encontraron documentos relevantes."
                
                # Create hybrid prompt
                hybrid_prompt = PromptTemplate.from_template("""
                You are a hybrid Q&A agent that combines database knowledge with document knowledge.
                
                CONTEXT:
                - Database Results: {sql_results}
                - Document Knowledge: {qdrant_results}
                - User Question: {question}
                
                INSTRUCTIONS:
                1. Analyze both the database results and document knowledge
                2. Combine insights from both sources to provide a comprehensive answer
                3. If the question requires specific data from the database, prioritize that
                4. If the question requires contextual knowledge from documents, use that
                5. If both are needed, synthesize the information intelligently
                6. Always provide clear, actionable insights
                
                RESPONSE FORMAT:
                - Start with a direct answer to the question
                - Provide supporting evidence from both sources
                - Include any relevant business insights or recommendations
                - If there are limitations or missing information, mention them
                
                Answer: """)
                
                # Generate response
                response = hybrid_prompt.invoke({
                    "sql_results": sql_results,
                    "qdrant_results": qdrant_text,
                    "question": question
                })
                
                final_answer = self.config.langchain_llm.invoke(response)
                return final_answer.content
                
            except Exception as e:
                print(f"Error generating final answer: {e}")
                return f"Error generating response: {str(e)}"
        
        self.tools = {
            "analyze_question_type": analyze_question_type,
            "query_database": query_database,
            "search_qdrant": search_qdrant,
            "generate_final_answer": generate_final_answer
        }
        
        self.tool_executor = ToolExecutor(self.tools)
    
    def _is_duplicate_content(self, content: str, seen_contents: set) -> bool:
        """Check if content is similar to already seen content."""
        if not content:
            return True
            
        # Create fingerprint from first 100 characters
        fingerprint = content[:100].lower().strip()
        
        # Check for exact matches
        if fingerprint in seen_contents:
            return True
            
        # Check for high similarity (>80% overlap)
        for seen in seen_contents:
            if len(fingerprint) > 20 and len(seen) > 20:
                similarity = self._calculate_similarity(fingerprint, seen)
                if similarity > 0.8:
                    return True
                    
        return False
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two texts using simple character overlap."""
        if not text1 or not text2:
            return 0.0
            
        # Convert to sets of characters for simple overlap calculation
        set1 = set(text1)
        set2 = set(text2)
        
        if not set1 or not set2:
            return 0.0
            
        intersection = set1.intersection(set2)
        union = set1.union(set2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def setup_graph(self):
        """Setup the LangGraph workflow."""
        
        def analyze_question(state: AgentState) -> AgentState:
            """Analyze the question type."""
            question_type = self.tools["analyze_question_type"](state["question"])
            return {**state, "question_type": question_type}
        
        def query_database_node(state: AgentState) -> AgentState:
            """Query the database if needed."""
            if state["question_type"]["needs_database"] and self.sql_agent:
                sql_results = self.tools["query_database"](state["question"])
                return {**state, "sql_results": sql_results}
            return {**state, "sql_results": "No database query needed."}
        
        def search_qdrant_node(state: AgentState) -> AgentState:
            """Search Qdrant if needed."""
            if state["question_type"]["needs_documents"] and self.qdrant_available:
                qdrant_results = self.tools["search_qdrant"](state["question"])
                return {**state, "qdrant_results": qdrant_results}
            return {**state, "qdrant_results": []}
        
        def generate_answer_node(state: AgentState) -> AgentState:
            """Generate the final answer."""
            final_answer = self.tools["generate_final_answer"](
                state["question"], 
                state["sql_results"], 
                state["qdrant_results"]
            )
            return {**state, "final_answer": final_answer}
        
        def error_handler(state: AgentState) -> AgentState:
            """Handle errors in the workflow."""
            error_msg = "Error en el procesamiento de la pregunta."
            return {**state, "error": error_msg, "final_answer": error_msg}
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze_question", analyze_question)
        workflow.add_node("query_database", query_database_node)
        workflow.add_node("search_qdrant", search_qdrant_node)
        workflow.add_node("generate_answer", generate_answer_node)
        workflow.add_node("error_handler", error_handler)
        
        # Add edges
        workflow.set_entry_point("analyze_question")
        workflow.add_edge("analyze_question", "query_database")
        workflow.add_edge("query_database", "search_qdrant")
        workflow.add_edge("search_qdrant", "generate_answer")
        workflow.add_edge("generate_answer", END)
        
        # Add error handling
        workflow.add_edge("error_handler", END)
        
        # Compile the graph
        self.graph = workflow.compile()
    
    def answer_question(self, question: str) -> str:
        """
        Answer a complex business question using the LangGraph workflow.
        
        Args:
            question: User question
            
        Returns:
            Comprehensive answer combining both sources
        """
        try:
            # Initialize state
            initial_state = {
                "question": question,
                "question_type": {},
                "sql_results": "",
                "qdrant_results": [],
                "final_answer": "",
                "error": None
            }
            
            # Execute the graph
            result = self.graph.invoke(initial_state)
            
            # Return the final answer
            if result.get("error"):
                return result["error"]
            else:
                return result["final_answer"]
                
        except Exception as e:
            print(f"Error in LangGraph workflow: {e}")
            return f"Error procesando la pregunta: {str(e)}"