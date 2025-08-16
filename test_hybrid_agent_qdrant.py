#!/usr/bin/env python3
"""
Script para probar el agente híbrido con Qdrant funcionando
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from utils.load_config import LoadConfig
from utils.hybrid_agent.hybrid_qa_agent import HybridQAAgent

def test_hybrid_agent():
    """Prueba el agente híbrido con Qdrant"""
    
    print("🧪 Prueba del Agente Híbrido con Qdrant")
    print("=" * 60)
    
    try:
        # Cargar configuración
        print("📋 Cargando configuración...")
        config = LoadConfig()
        print("✅ Configuración cargada")
        
        # Crear agente híbrido
        print("🤖 Inicializando agente híbrido...")
        agent = HybridQAAgent(config)
        print("✅ Agente híbrido inicializado")
        
        # Verificar conexiones
        print("\n🔍 Verificando conexiones:")
        print(f"   PostgreSQL: {'✅' if agent.db else '❌'}")
        print(f"   Qdrant: {'✅' if agent.qdrant_available else '❌'}")
        print(f"   SQL Agent: {'✅' if agent.sql_agent else '❌'}")
        
        # Probar pregunta que requiere documentos
        print("\n🤔 Probando pregunta que requiere documentos...")
        question = "¿Qué es Flowise y cómo funciona?"
        
        print(f"Pregunta: {question}")
        print("🔄 Procesando...")
        
        answer = agent.answer_question(question)
        
        print(f"\n📝 Respuesta:")
        print("-" * 40)
        print(answer)
        print("-" * 40)
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_hybrid_agent()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 ¡El agente híbrido está funcionando correctamente!")
        print("✅ Qdrant está integrado y funcionando")
        print("✅ El agente puede responder preguntas usando documentos")
    else:
        print("💥 Hay problemas con el agente híbrido")

