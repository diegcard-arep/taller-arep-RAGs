"""
Script de verificación para el sistema RAG
Verifica que todas las configuraciones estén correctas
"""
import os
from dotenv import load_dotenv
from pinecone import Pinecone
import json

# Cargar variables de entorno
load_dotenv()

def check_env_variables():
    """Verifica que todas las variables de entorno estén configuradas"""
    print("🔍 Verificando variables de entorno...")
    
    required_vars = ["OPENAI_API_KEY", "PINECONE_API_KEY", "PINECONE_INDEX_NAME"]
    missing_vars = []
    
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
        else:
            print(f"   ✅ {var}: configurada")
    
    if missing_vars:
        print(f"\n   ❌ Variables faltantes: {', '.join(missing_vars)}")
        return False
    
    print("   ✅ Todas las variables de entorno están configuradas\n")
    return True

def check_pinecone_connection():
    """Verifica la conexión con Pinecone y muestra información del índice"""
    print("🔍 Verificando conexión con Pinecone...")
    
    try:
        pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
        index_name = os.getenv("PINECONE_INDEX_NAME")
        
        # Listar índices
        indexes = pc.list_indexes()
        print(f"   ✅ Conexión exitosa con Pinecone")
        print(f"   📊 Índices disponibles:")
        
        for idx in indexes:
            idx_dict = idx.to_dict()
            print(f"\n      Nombre: {idx_dict['name']}")
            print(f"      Dimensión: {idx_dict['dimension']}")
            print(f"      Métrica: {idx_dict['metric']}")
            print(f"      Estado: {idx_dict['status']['state']}")
            print(f"      Cloud: {idx_dict['spec']['serverless']['cloud']}")
            print(f"      Región: {idx_dict['spec']['serverless']['region']}")
        
        # Verificar el índice específico
        index = pc.Index(index_name)
        stats = index.describe_index_stats()
        
        print(f"\n   📊 Estadísticas del índice '{index_name}':")
        print(f"      Total de vectores: {stats.total_vector_count}")
        print(f"      Dimensión: {stats.dimension}")
        
        if stats.dimension != 512:
            print(f"      ⚠️  ADVERTENCIA: La dimensión es {stats.dimension}, pero debería ser 512 para text-embedding-3-small")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error al conectar con Pinecone: {str(e)}")
        return False

def check_openai_connection():
    """Verifica la conexión con OpenAI"""
    print("\n🔍 Verificando conexión con OpenAI...")
    
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        # Intentar hacer una pequeña llamada
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "test"}],
            max_tokens=5
        )
        
        print(f"   ✅ Conexión exitosa con OpenAI")
        print(f"   🤖 Modelo de prueba: gpt-4o-mini")
        return True
        
    except Exception as e:
        print(f"   ❌ Error al conectar con OpenAI: {str(e)}")
        return False

def main():
    """Función principal"""
    print("="*80)
    print("Sistema RAG - Verificación de Configuración")
    print("="*80 + "\n")
    
    # Verificar variables de entorno
    env_ok = check_env_variables()
    
    if not env_ok:
        print("\n❌ Por favor configura las variables de entorno faltantes en el archivo .env")
        return
    
    # Verificar Pinecone
    pinecone_ok = check_pinecone_connection()
    
    # Verificar OpenAI
    openai_ok = check_openai_connection()
    
    # Resumen
    print("\n" + "="*80)
    print("Resumen de Verificación")
    print("="*80)
    print(f"   Variables de entorno: {'✅ OK' if env_ok else '❌ ERROR'}")
    print(f"   Conexión Pinecone: {'✅ OK' if pinecone_ok else '❌ ERROR'}")
    print(f"   Conexión OpenAI: {'✅ OK' if openai_ok else '❌ ERROR'}")
    
    if env_ok and pinecone_ok and openai_ok:
        print("\n✅ ¡Todo está listo! Puedes ejecutar el notebook taller9.ipynb")
    else:
        print("\n❌ Hay problemas con la configuración. Por favor revisa los errores.")
    
    print("="*80)

if __name__ == "__main__":
    main()

