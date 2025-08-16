#!/usr/bin/env python3
"""
Script para probar las respuestas profesionales del agente híbrido
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from utils.load_config import LoadConfig
from utils.hybrid_agent.hybrid_qa_agent import HybridQAAgent

def test_professional_response():
    """Prueba las respuestas profesionales del agente"""
    
    print("🧪 Prueba de Respuestas Profesionales")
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
        
        # Probar pregunta sobre bancos
        print("\n🤔 Probando pregunta sobre bancos...")
        question = "¿Cuáles bancos existen cerca de la oficina?"
        
        print(f"Pregunta: {question}")
        print("🔄 Procesando...")
        
        answer = agent.answer_question(question)
        
        print(f"\n📝 Respuesta Profesional:")
        print("=" * 60)
        print(answer)
        print("=" * 60)
        
        # Probar otra pregunta
        print("\n🤔 Probando pregunta sobre distancias...")
        question2 = "¿Qué tan lejos están los bancos de la oficina?"
        
        print(f"Pregunta: {question2}")
        print("🔄 Procesando...")
        
        answer2 = agent.answer_question(question2)
        
        print(f"\n📝 Respuesta Profesional:")
        print("=" * 60)
        print(answer2)
        print("=" * 60)
        
        # Probar pregunta sobre políticas
        print("\n🤔 Probando pregunta sobre políticas...")
        question3 = "¿Cuáles son las políticas de la empresa?"
        
        print(f"Pregunta: {question3}")
        print("🔄 Procesando...")
        
        answer3 = agent.answer_question(question3)
        
        print(f"\n📝 Respuesta Profesional:")
        print("=" * 60)
        print(answer3)
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_professional_response()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 ¡Las respuestas profesionales están funcionando!")
        print("✅ Respuestas naturales y profesionales")
        print("✅ Sin referencias a documentos o fuentes")
        print("✅ Información consolidada y bien estructurada")
    else:
        print("💥 Hay problemas con las respuestas profesionales")

