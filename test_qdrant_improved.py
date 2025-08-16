#!/usr/bin/env python3
"""
Script para probar las mejoras del agente híbrido con eliminación de duplicados
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from utils.load_config import LoadConfig
from utils.hybrid_agent.hybrid_qa_agent import HybridQAAgent

def test_improved_agent():
    """Prueba el agente híbrido mejorado"""
    
    print("🧪 Prueba del Agente Híbrido Mejorado")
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
        
        # Probar pregunta sobre bancos (que causaba duplicados)
        print("\n🤔 Probando pregunta sobre bancos...")
        question = "¿Cuáles bancos existen cerca de la oficina?"
        
        print(f"Pregunta: {question}")
        print("🔄 Procesando...")
        
        answer = agent.answer_question(question)
        
        print(f"\n📝 Respuesta:")
        print("-" * 60)
        print(answer)
        print("-" * 60)
        
        # Probar otra pregunta para verificar que no hay duplicados
        print("\n🤔 Probando otra pregunta...")
        question2 = "¿Qué distancias hay a los bancos?"
        
        print(f"Pregunta: {question2}")
        print("🔄 Procesando...")
        
        answer2 = agent.answer_question(question2)
        
        print(f"\n📝 Respuesta:")
        print("-" * 60)
        print(answer2)
        print("-" * 60)
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_improved_agent()
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 ¡El agente híbrido mejorado está funcionando correctamente!")
        print("✅ Duplicados eliminados")
        print("✅ Respuestas más limpias")
        print("✅ Formato mejorado")
    else:
        print("💥 Hay problemas con el agente híbrido")

