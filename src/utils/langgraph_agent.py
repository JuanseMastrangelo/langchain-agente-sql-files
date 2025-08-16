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
import langsmith
from .session_manager import SessionManager

# Configure LangSmith for logging
langsmith.set_tracing_project_name("qdrant-postgres-agent")

class AgentState(TypedDict):
    """State for the LangGraph agent."""
    messages: Annotated[List, "The messages in the conversation"]
    question: Annotated[str, "The user's question"]
    sql_results: Annotated[str, "Results from SQL database query"]
    qdrant_results: Annotated[str, "Results from Qdrant search"]
    final_answer: Annotated[str, "The final answer to the user's question"]
    question_type: Annotated[Dict[str, bool], "Analysis of question type"]
    session_id: Annotated[str, "Session identifier"]

class LangGraphQdrantPostgresAgent:
    """
    LangGraph-based agent that combines PostgreSQL database queries with Qdrant vector search
    to answer complex business questions using both structured data and document knowledge.
    """
    
    def __init__(self, config):
        """
        Initialize the LangGraph agent with configuration.
        
        Args:
            config: Configuration object containing database and Qdrant settings
        """
        self.config = config
        self.qdrant_available = False
        self.setup_connections()
        self.setup_graph()
        
        # Initialize session manager
        self.session_manager = SessionManager(self.config.postgres_connection_string)
        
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
    
    def setup_graph(self):
        """Setup the LangGraph workflow."""
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("analyze_question", self.analyze_question_type)
        workflow.add_node("query_database", self.query_database_node)
        workflow.add_node("search_qdrant", self.search_qdrant_node)
        workflow.add_node("generate_answer", self.generate_final_answer)
        workflow.add_node("save_session", self.save_session_node)
        
        # Set entry point
        workflow.set_entry_point("analyze_question")
        
        # Add edges
        workflow.add_edge("analyze_question", "query_database")
        workflow.add_edge("query_database", "search_qdrant")
        workflow.add_edge("search_qdrant", "generate_answer")
        workflow.add_edge("generate_answer", "save_session")
        workflow.add_edge("save_session", END)
        
        # Compile the graph
        self.app = workflow.compile()
    
    def analyze_question_type(self, state: AgentState) -> AgentState:
        """Analyze the type of question to determine which sources to use."""
        question = state["question"]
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
            
        state["question_type"] = {
            'needs_database': needs_db,
            'needs_documents': needs_docs
        }
        
        return state
    
    def query_database_node(self, state: AgentState) -> AgentState:
        """Query the PostgreSQL database using the SQL agent."""
        question = state["question"]
        question_type = state["question_type"]
        
        if question_type['needs_database'] and self.sql_agent:
            print("🔍 Querying database...")
            try:
                result = self.sql_agent.invoke({"input": question})
                state["sql_results"] = result["output"]
            except Exception as e:
                print(f"Error querying database: {e}")
                state["sql_results"] = f"Error accessing database: {str(e)}"
        else:
            state["sql_results"] = ""
            
        return state
    
    def search_qdrant_node(self, state: AgentState) -> AgentState:
        """Search Qdrant for relevant documents."""
        question = state["question"]
        question_type = state["question_type"]
        
        if question_type['needs_documents'] and self.qdrant_available:
            print("📄 Searching documents...")
            documents = self.search_qdrant(question)
            if documents:
                # Format documents more cleanly
                qdrant_results = "Información de documentos:\n"
                for i, doc in enumerate(documents, 1):
                    # Clean and truncate content if too long
                    content = doc['content'].strip()
                    if len(content) > 500:
                        content = content[:500] + "..."
                    
                    qdrant_results += f"{i}. {content}\n"
                    
                    # Only show metadata if it's relevant
                    if doc['metadata'] and 'source' in doc['metadata']:
                        qdrant_results += f"   Fuente: {doc['metadata'].get('source', 'N/A')}\n"
                state["qdrant_results"] = qdrant_results
            else:
                state["qdrant_results"] = "No se encontraron documentos relevantes en Qdrant."
        elif question_type['needs_documents'] and not self.qdrant_available:
            state["qdrant_results"] = "⚠️ Qdrant no está disponible actualmente. No se pueden buscar documentos."
        else:
            state["qdrant_results"] = ""
            
        return state
    
    def generate_final_answer(self, state: AgentState) -> AgentState:
        """Generate the final answer combining both sources."""
        question = state["question"]
        sql_results = state["sql_results"]
        qdrant_results = state["qdrant_results"]
        
        # Create the hybrid prompt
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
        
        # Process results and generate professional response
        if sql_results and qdrant_results and "no está disponible" not in qdrant_results:
            print("🔗 Combinando resultados...")
            response = hybrid_prompt.invoke({
                "sql_results": sql_results,
                "qdrant_results": qdrant_results,
                "question": question
            })
            
            # Get final answer from LLM
            final_answer = self.config.langchain_llm.invoke(response)
            state["final_answer"] = final_answer.content
        elif qdrant_results and "no está disponible" not in qdrant_results:
            # Only documents available - process them professionally
            print("📝 Procesando documentos...")
            state["final_answer"] = self._process_documents_only(question, qdrant_results)
        elif sql_results:
            # Only database available
            state["final_answer"] = sql_results
        else:
            # If neither source worked, provide helpful message
            if not self.sql_agent and not self.qdrant_available:
                state["final_answer"] = "❌ Error: Ni la base de datos ni Qdrant están disponibles. Por favor, verifica las conexiones."
            elif not self.sql_agent:
                state["final_answer"] = "❌ Error: Base de datos no disponible."
            else:
                state["final_answer"] = "❌ Error: No se encontró información relevante para tu pregunta."
        
        return state
    
    def save_session_node(self, state: AgentState) -> AgentState:
        """Save session state and conversation history."""
        session_id = state.get("session_id")
        if not session_id:
            return state
        
        try:
            # Add message to conversation history
            message = {
                "question": state["question"],
                "answer": state["final_answer"],
                "sql_results": state["sql_results"],
                "qdrant_results": state["qdrant_results"],
                "question_type": state["question_type"]
            }
            
            self.session_manager.add_message(session_id, message)
            
            # Update agent state
            agent_state = {
                "last_question": state["question"],
                "last_answer": state["final_answer"],
                "question_type": state["question_type"],
                "timestamp": state.get("timestamp", "")
            }
            
            self.session_manager.update_agent_state(session_id, agent_state)
            
            # Log analytics event
            self.session_manager.log_analytics_event(
                session_id, 
                "question_answered",
                {
                    "question_length": len(state["question"]),
                    "answer_length": len(state["final_answer"]),
                    "used_database": bool(state["sql_results"]),
                    "used_qdrant": bool(state["qdrant_results"])
                }
            )
            
        except Exception as e:
            print(f"Error saving session: {e}")
        
        return state
    
    def search_qdrant(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Search Qdrant for relevant documents.
        
        Args:
            query: Search query
            limit: Maximum number of results
            
        Returns:
            List of relevant documents
        """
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
    
    def _is_duplicate_content(self, content: str, seen_contents: set) -> bool:
        """
        Check if content is similar to already seen content.
        
        Args:
            content: Content to check
            seen_contents: Set of seen content fingerprints
            
        Returns:
            True if content is duplicate
        """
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
        """
        Calculate similarity between two texts using simple character overlap.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score (0-1)
        """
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
    
    def _process_documents_only(self, question: str, qdrant_results: str) -> str:
        """
        Process documents and generate a professional response.
        
        Args:
            question: User question
            qdrant_results: Formatted document results
            
        Returns:
            Professional response based on documents
        """
        if not qdrant_results or "No se encontraron" in qdrant_results:
            return "No encontré información relevante en los documentos disponibles."
        
        # Create a prompt for processing documents
        document_prompt = PromptTemplate.from_template("""
        Eres un asistente profesional que responde preguntas basándose en documentos proporcionados.
        
        PREGUNTA DEL USUARIO: {question}
        
        DOCUMENTOS DISPONIBLES:
        {documents}
        
        INSTRUCCIONES:
        1. Analiza la pregunta del usuario
        2. Extrae la información relevante de los documentos
        3. Proporciona una respuesta clara, profesional y bien estructurada
        4. No menciones "documentos", "fuentes" o "metadata"
        5. Responde de manera natural como si tuvieras el conocimiento directamente
        6. Si hay información duplicada, consolídala en una respuesta coherente
        7. Usa un tono profesional pero amigable
        
        RESPUESTA: """)
        
        # Generate response
        try:
            response = document_prompt.invoke({
                "question": question,
                "documents": qdrant_results
            })
            
            final_answer = self.config.langchain_llm.invoke(response)
            return final_answer.content
            
        except Exception as e:
            print(f"Error processing documents: {e}")
            return "Error procesando documentos. Por favor, intenta de nuevo."
    
    def answer_question(self, question: str, session_id: str = None) -> str:
        """
        Answer a complex business question using both database and document knowledge.
        
        Args:
            question: User question
            session_id: Optional session ID for persistence
            
        Returns:
            Comprehensive answer combining both sources
        """
        # Initialize state
        state = {
            "messages": [],
            "question": question,
            "sql_results": "",
            "qdrant_results": "",
            "final_answer": "",
            "question_type": {},
            "session_id": session_id or ""
        }
        
        # Run the graph
        try:
            result = self.app.invoke(state)
            return result["final_answer"]
        except Exception as e:
            print(f"Error running LangGraph: {e}")
            return f"Error procesando la pregunta: {str(e)}"
    
    def get_session_history(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Get conversation history for a session.
        
        Args:
            session_id: Session identifier
            
        Returns:
            List of conversation messages
        """
        session_data = self.session_manager.get_session(session_id)
        if session_data:
            return session_data.get("conversation_history", [])
        return []
    
    def create_session(self, user_id: str, session_id: str = None) -> str:
        """
        Create a new session for a user.
        
        Args:
            user_id: User identifier
            session_id: Optional custom session ID
            
        Returns:
            Session ID
        """
        return self.session_manager.create_session(user_id, session_id)