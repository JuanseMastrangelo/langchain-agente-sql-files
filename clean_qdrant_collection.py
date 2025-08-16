#!/usr/bin/env python3
"""
Script para limpiar la colección de Qdrant
"""

import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient

def clean_qdrant_collection():
    """Limpia la colección de Qdrant"""
    
    # Cargar variables de entorno
    load_dotenv()
    
    # Obtener credenciales de Qdrant
    qdrant_host_raw = os.getenv("QDRANT_HOST", "")
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "")
    qdrant_collection_name = os.getenv("QDRANT_COLLECTION_NAME", "")
    
    # Limpiar el host (remover http:// si está presente)
    if qdrant_host_raw.startswith("http://"):
        qdrant_host = qdrant_host_raw.replace("http://", "")
    elif qdrant_host_raw.startswith("https://"):
        qdrant_host = qdrant_host_raw.replace("https://", "")
    else:
        qdrant_host = qdrant_host_raw
    
    print("🧹 Limpieza de Colección Qdrant")
    print("=" * 50)
    print(f"🔧 Configuración:")
    print(f"   Host: {qdrant_host}")
    print(f"   Puerto: 80 (Coolify)")
    print(f"   Collection: {qdrant_collection_name}")
    print()
    
    try:
        # Crear cliente de Qdrant
        client = QdrantClient(
            url=f"http://{qdrant_host}:80",
            api_key=qdrant_api_key,
            timeout=30.0
        )
        
        # Verificar que la colección existe
        collections = client.get_collections()
        collection_exists = any(c.name == qdrant_collection_name for c in collections.collections)
        
        if not collection_exists:
            print(f"❌ La colección '{qdrant_collection_name}' no existe")
            print("Colecciones disponibles:")
            for collection in collections.collections:
                print(f"   - {collection.name}")
            return False
        
        # Obtener información de la colección
        collection_info = client.get_collection(qdrant_collection_name)
        points_count = collection_info.points_count
        
        print(f"📊 Información de la colección:")
        print(f"   Nombre: {qdrant_collection_name}")
        print(f"   Puntos: {points_count}")
        print(f"   Vector size: {collection_info.config.params.vectors.size}")
        print(f"   Distance: {collection_info.config.params.vectors.distance}")
        print()
        
        if points_count == 0:
            print("✅ La colección ya está vacía")
            return True
        
        # Preguntar al usuario qué hacer
        print("¿Qué quieres hacer?")
        print("1. Eliminar todos los puntos (mantener colección)")
        print("2. Eliminar la colección completa")
        print("3. Cancelar")
        
        while True:
            choice = input("\nSelecciona una opción (1-3): ").strip()
            
            if choice == "1":
                print(f"\n🗑️ Eliminando todos los puntos de '{qdrant_collection_name}'...")
                
                # Eliminar todos los puntos
                client.delete(
                    collection_name=qdrant_collection_name,
                    points_selector={"all": True}
                )
                
                print(f"✅ Se eliminaron {points_count} puntos de la colección")
                return True
                
            elif choice == "2":
                print(f"\n🗑️ Eliminando la colección '{qdrant_collection_name}' completamente...")
                
                # Eliminar la colección completa
                client.delete_collection(qdrant_collection_name)
                
                print(f"✅ Colección '{qdrant_collection_name}' eliminada completamente")
                return True
                
            elif choice == "3":
                print("❌ Operación cancelada")
                return False
                
            else:
                print("❌ Opción inválida. Por favor selecciona 1, 2 o 3.")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def recreate_collection():
    """Recrea la colección después de eliminarla"""
    
    # Cargar variables de entorno
    load_dotenv()
    
    # Obtener credenciales de Qdrant
    qdrant_host_raw = os.getenv("QDRANT_HOST", "")
    qdrant_api_key = os.getenv("QDRANT_API_KEY", "")
    qdrant_collection_name = os.getenv("QDRANT_COLLECTION_NAME", "")
    
    # Limpiar el host
    if qdrant_host_raw.startswith("http://"):
        qdrant_host = qdrant_host_raw.replace("http://", "")
    elif qdrant_host_raw.startswith("https://"):
        qdrant_host = qdrant_host_raw.replace("https://", "")
    else:
        qdrant_host = qdrant_host_raw
    
    try:
        # Crear cliente de Qdrant
        client = QdrantClient(
            url=f"http://{qdrant_host}:80",
            api_key=qdrant_api_key,
            timeout=30.0
        )
        
        print(f"\n🔄 Recreando colección '{qdrant_collection_name}'...")
        
        # Crear la colección con la configuración por defecto para text-embedding-ada-002
        from qdrant_client.models import Distance, VectorParams
        
        client.create_collection(
            collection_name=qdrant_collection_name,
            vectors_config=VectorParams(
                size=1536,  # Dimensiones para text-embedding-ada-002
                distance=Distance.COSINE
            )
        )
        
        print(f"✅ Colección '{qdrant_collection_name}' recreada exitosamente")
        return True
        
    except Exception as e:
        print(f"❌ Error recreando la colección: {e}")
        return False

if __name__ == "__main__":
    print("🧹 Herramienta de Limpieza de Qdrant")
    print("=" * 50)
    
    # Limpiar colección
    success = clean_qdrant_collection()
    
    if success:
        print("\n" + "=" * 50)
        print("🎉 ¡Limpieza completada!")
        
        # Preguntar si quiere recrear la colección
        recreate = input("\n¿Quieres recrear la colección vacía? (s/n): ").strip().lower()
        if recreate in ['s', 'si', 'sí', 'y', 'yes']:
            recreate_collection()
    else:
        print("\n" + "=" * 50)
        print("💥 La limpieza no se completó")

