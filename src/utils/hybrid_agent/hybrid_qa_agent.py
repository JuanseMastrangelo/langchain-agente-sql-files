import os
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from langchain_community.utilities import SQLDatabase
from langchain_community.agent_toolkits import create_sql_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
from sqlalchemy import create_engine

class HybridQAAgent:
    """
    Hybrid Q&A Agent that combines PostgreSQL database queries with Qdrant vector search
    to answer complex business questions using both structured data and document knowledge.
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
        self.setup_prompts()
        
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
        
    def setup_prompts(self):
        """Setup prompts for different types of queries."""
        self.hybrid_prompt = PromptTemplate.from_template("""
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
    
    def _process_documents_only(self, question: str, documents: List[Dict]) -> str:
        """
        Process documents and generate a professional response.
        
        Args:
            question: User question
            documents: List of relevant documents
            
        Returns:
            Professional response based on documents
        """
        if not documents:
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
        
        # Format documents for the prompt
        formatted_docs = ""
        for i, doc in enumerate(documents, 1):
            content = doc['content'].strip()
            # Clean up the content
            content = content.replace("Mensaje:", "").replace("Document Knowledge:", "").strip()
            formatted_docs += f"Documento {i}: {content}\n\n"
        
        # Generate response
        try:
            response = document_prompt.invoke({
                "question": question,
                "documents": formatted_docs
            })
            
            final_answer = self.config.langchain_llm.invoke(response)
            return final_answer.content
            
        except Exception as e:
            print(f"Error processing documents: {e}")
            # Fallback: return a simple summary
            return self._create_simple_summary(documents)
    
    def _create_simple_summary(self, documents: List[Dict]) -> str:
        """
        Create a simple summary when document processing fails.
        
        Args:
            documents: List of documents
            
        Returns:
            Simple summary
        """
        if not documents:
            return "No encontré información relevante."
        
        # Extract and clean content from the first document
        content = documents[0]['content'].strip()
        
        # Remove common prefixes
        content = content.replace("Mensaje:", "").replace("Document Knowledge:", "").strip()
        
        # Truncate if too long
        if len(content) > 1000:
            content = content[:1000] + "..."
        
        return content
            
    def query_database(self, question: str) -> str:
        """
        Query the PostgreSQL database using the SQL agent.
        
        Args:
            question: User question
            
        Returns:
            Database query result
        """
        if not self.sql_agent:
            return "Error: Base de datos no disponible"
            
        try:
            result = self.sql_agent.invoke({"input": question})
            return result["output"]
        except Exception as e:
            print(f"Error querying database: {e}")
            return f"Error accessing database: {str(e)}"
            
    def analyze_question_type(self, question: str) -> Dict[str, bool]:
        """
        Analyze the type of question to determine which sources to use.
        
        Args:
            question: User question
            
        Returns:
            Dictionary indicating which sources to use
        """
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
        
    def answer_question(self, question: str) -> str:
        """
        Answer a complex business question using both database and document knowledge.
        
        Args:
            question: User question
            
        Returns:
            Comprehensive answer combining both sources
        """
        # Analyze question type
        question_type = self.analyze_question_type(question)
        
        sql_results = ""
        qdrant_results = ""
        
        # Query database if needed and available
        if question_type['needs_database'] and self.sql_agent:
            print("🔍 Querying database...")
            sql_results = self.query_database(question)
            
        # Search documents if needed and available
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
            else:
                qdrant_results = "No se encontraron documentos relevantes en Qdrant."
        elif question_type['needs_documents'] and not self.qdrant_available:
            qdrant_results = "⚠️ Qdrant no está disponible actualmente. No se pueden buscar documentos."
                
        # Process results and generate professional response
        if sql_results and qdrant_results and "no está disponible" not in qdrant_results:
            print("🔗 Combinando resultados...")
            response = self.hybrid_prompt.invoke({
                "sql_results": sql_results,
                "qdrant_results": qdrant_results,
                "question": question
            })
            
            # Get final answer from LLM
            final_answer = self.config.langchain_llm.invoke(response)
            return final_answer.content
        elif qdrant_results and "no está disponible" not in qdrant_results:
            # Only documents available - process them professionally
            print("📝 Procesando documentos...")
            return self._process_documents_only(question, documents)
        elif sql_results:
            # Only database available
            return sql_results
        else:
            # If neither source worked, provide helpful message
            if not self.sql_agent and not self.qdrant_available:
                return "❌ Error: Ni la base de datos ni Qdrant están disponibles. Por favor, verifica las conexiones."
            elif not self.sql_agent:
                return "❌ Error: Base de datos no disponible."
            else:
                return "❌ Error: No se encontró información relevante para tu pregunta."
