#!/usr/bin/env python3
"""
Script de diagnóstico para verificar la conexión con Qdrant y entender el problema
con la información de bancos en Córdoba.
"""

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from openai import OpenAI

# Cargar variables de entorno
load_dotenv()

def check_qdrant_connection():
    """Verificar la conexión con Qdrant."""
    print("🔍 Verificando conexión con Qdrant...")
    
    # Obtener configuración de Qdrant
    qdrant_host = os.getenv("QDRANT_HOST", "localhost")
    qdrant_port = os.getenv("QDRANT_PORT", "6333")
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "")
    qdrant_collection_name = os.getenv("QDRANT_COLLECTION_NAME", "default_collection")
    
    print(f"Configuración Qdrant:")
    print(f"  Host: {qdrant_host}")
    print(f"  Port: {qdrant_port}")
    print(f"  API Key: {'Sí' if qdrant_api_key else 'No'}")
    print(f"  Collection: {qdrant_collection_name}")
    
    try:
        # Conectar a Qdrant
        if qdrant_api_key:
            qdrant_url = f"https://{qdrant_host}:{qdrant_port}"
            client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        else:
            qdrant_url = f"http://{qdrant_host}:{qdrant_port}"
            client = QdrantClient(host=qdrant_host, port=int(qdrant_port))
        
        print(f"✅ Conexión exitosa a: {qdrant_url}")
        
        # Verificar colecciones disponibles
        collections = client.get_collections()
        print(f"\n📚 Colecciones disponibles:")
        for collection in collections.collections:
            print(f"  - {collection.name}")
            
        # Verificar si existe la colección configurada
        try:
            collection_info = client.get_collection(qdrant_collection_name)
            print(f"\n✅ Colección '{qdrant_collection_name}' encontrada")
            print(f"  Puntos: {collection_info.points_count}")
            print(f"  Vectores: {collection_info.vectors_count}")
            
            # Buscar información sobre bancos
            search_banks_info(client, qdrant_collection_name)
            
        except Exception as e:
            print(f"❌ Error con la colección '{qdrant_collection_name}': {e}")
            
    except Exception as e:
        print(f"❌ Error conectando a Qdrant: {e}")

def search_banks_info(client, collection_name):
    """Buscar información específica sobre bancos en Córdoba."""
    print(f"\n🏦 Buscando información sobre bancos en Córdoba...")
    
    # Crear embeddings para la búsqueda
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key:
        print("❌ No se encontró OPENAI_API_KEY")
        return
        
    openai_client = OpenAI(api_key=openai_api_key)
    embedding_model = os.getenv("embed_deployment_name", "text-embedding-ada-002")
    
    # Términos de búsqueda relacionados con bancos
    search_terms = [
        "bancos Córdoba",
        "distancias peatonales",
        "25 de Mayo 267",
        "BBVA",
        "Banco Macro",
        "Banco Supervielle"
    ]
    
    for term in search_terms:
        print(f"\n🔍 Buscando: '{term}'")
        try:
            # Crear embedding
            response = openai_client.embeddings.create(
                input=term,
                model=embedding_model
            )
            query_embedding = response.data[0].embedding
            
            # Buscar en Qdrant
            search_result = client.search(
                collection_name=collection_name,
                query_vector=query_embedding,
                limit=3
            )
            
            if search_result:
                print(f"  ✅ Encontrados {len(search_result)} resultados:")
                for i, result in enumerate(search_result, 1):
                    content = result.payload.get('content', '')
                    score = result.score
                    print(f"    {i}. Score: {score:.3f}")
                    print(f"       Contenido: {content[:200]}...")
                    if result.payload.get('metadata'):
                        print(f"       Metadata: {result.payload.get('metadata')}")
            else:
                print(f"  ❌ No se encontraron resultados")
                
        except Exception as e:
            print(f"  ❌ Error en la búsqueda: {e}")

def test_hybrid_agent():
    """Probar el agente híbrido directamente."""
    print(f"\n🤖 Probando agente híbrido...")
    
    try:
        from src.utils.load_config import LoadConfig
        from src.utils.hybrid_agent.hybrid_qa_agent import HybridQAAgent
        
        # Cargar configuración
        config = LoadConfig()
        
        # Inicializar agente híbrido
        hybrid_agent = HybridQAAgent(config)
        
        # Pregunta de prueba
        test_question = "¿Cuáles son las distancias peatonales desde la oficina hasta los bancos más cercanos?"
        print(f"Pregunta: {test_question}")
        
        # Obtener respuesta
        response = hybrid_agent.answer_question(test_question)
        print(f"Respuesta: {response}")
        
    except Exception as e:
        print(f"❌ Error probando agente híbrido: {e}")

if __name__ == "__main__":
    print("🚀 Iniciando diagnóstico de Qdrant...\n")
    
    # Verificar conexión
    check_qdrant_connection()
    
    # Probar agente híbrido
    test_hybrid_agent()
    
    print("\n✅ Diagnóstico completado.")
