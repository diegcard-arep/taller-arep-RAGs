# Build a RAG Agent with LangChain

**Autor:** Diego Alexander Cardena Beltran  
**Curso:** AREP - Arquitecturas Empresariales  
**Universidad:** Escuela Colombiana de Ingeniería Julio Garavito

## 📋 Descripción

Este proyecto implementa un sistema de **Retrieval-Augmented Generation (RAG)** que permite realizar consultas inteligentes sobre documentos web. El sistema combina la potencia de los Large Language Models (LLMs) con búsqueda semántica en bases de datos vectoriales para proporcionar respuestas precisas y contextualizadas.

### ¿Qué es RAG?

RAG (Retrieval-Augmented Generation) es una técnica que mejora las capacidades de los modelos de lenguaje al permitirles acceder a información externa relevante antes de generar una respuesta. Esto reduce las alucinaciones del modelo y permite trabajar con información actualizada sin necesidad de reentrenar el modelo.

## 🛠️ Tecnologías Utilizadas

- **[LangChain](https://www.langchain.com/)**: Framework para desarrollo de aplicaciones con LLMs
- **[OpenAI GPT-4o](https://openai.com/)**: Modelo de lenguaje para generación de respuestas
- **[Pinecone](https://www.pinecone.io/)**: Base de datos vectorial serverless para búsqueda semántica
- **[BeautifulSoup4](https://www.crummy.com/software/BeautifulSoup/)**: Librería para parsing de contenido HTML
- **Python 3.10+**: Lenguaje de programación principal

## 🏗️ Arquitectura del Sistema

```
┌─────────────────┐
│  Documento Web  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  WebBaseLoader  │ ──► Extrae contenido HTML
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Text Splitter   │ ──► Divide en chunks de 1000 caracteres
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ OpenAI Embeddings│ ──► Convierte a vectores (512 dims)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Pinecone Index  │ ──► Almacena vectores (arep-taller)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  RAG Agent      │ ──► Consulta + Búsqueda + Generación
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Respuesta     │
└─────────────────┘
```

## 📦 Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/diegcard-arep/taller-arep-RAGs.git
cd taller-arep-RAGs
```

### 2. Crear entorno virtual

```bash
python -m venv .venv
# En Windows PowerShell:
.\.venv\Scripts\activate
# En Linux/Mac:
source .venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -q langchain langchain-text-splitters langchain-community bs4
pip install -qU langchain-openai
pip install -qU langchain-pinecone
pip install -q python-dotenv
```

### 4. Configurar variables de entorno

Crea un archivo `.env` en la raíz del proyecto (puedes copiar `.env.example`):

```env
# OpenAI Configuration
OPENAI_API_KEY=sk-...

# Pinecone Configuration
PINECONE_API_KEY=pcsk_...
PINECONE_INDEX_NAME=arep-taller

# LangSmith Configuration (Optional - for debugging/tracing)
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=rag-tutorial
```

#### Obtener las API Keys:

- **OpenAI API Key**: https://platform.openai.com/api-keys
- **Pinecone API Key**: https://app.pinecone.io/
- **LangChain API Key** (opcional): https://smith.langchain.com/

### 5. Configurar Pinecone

Asegúrate de que tu índice de Pinecone tenga la siguiente configuración:
- **Nombre**: `arep-taller` (o el que hayas configurado en `.env`)
- **Dimensión**: `512` (para text-embedding-3-small)
- **Métrica**: `cosine`
- **Tipo**: Serverless (AWS us-east-1)

## 🚀 Uso

### Ejecutar el Notebook

1. Abre Jupyter Notebook o VS Code con la extensión de Jupyter
2. Abre el archivo `taller9.ipynb`
3. Ejecuta las celdas en orden secuencial

### Estructura del Notebook

El notebook está organizado en 5 secciones principales:

#### 1. Setup
- Instalación de dependencias
- Configuración inicial y variables de entorno
- Inicialización de modelos (GPT-4o y embeddings)
- Configuración de Pinecone

#### 2. Indexing: Carga y Procesamiento de Documentos
- **1.1 Carga de Documento Web**: Extrae contenido del blog de Lilian Weng
- **1.2 Visualización del Contenido**: Muestra vista previa del documento
- **1.3 División en Chunks**: Fragmenta el documento (1000 chars, 200 overlap)
- **1.4 Indexación en Pinecone**: Almacena los embeddings (512 dims)

#### 3. Retrieval and Generation: Creación del Agente RAG
- **2.1 Herramienta de Recuperación**: Define la función de búsqueda semántica
- **2.2 Configuración del Agente**: Inicializa el agente con GPT-4o

#### 4. Ejecución de Consultas
- Consulta compleja con múltiples búsquedas iterativas
- Consulta simple para verificación básica

#### 5. Verificación del Vector Store
- Estadísticas del índice de Pinecone
- Prueba de búsqueda semántica

## 💡 Ejemplo de Uso

```python
# Realizar una consulta al sistema RAG
query = "What is task decomposition?"

for event in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="values",
):
    event["messages"][-1].pretty_print()
```

El agente:
1. Recibe la pregunta del usuario
2. Usa la herramienta `retrieve_context` para buscar información relevante en Pinecone
3. Combina el contexto recuperado con la pregunta
4. Genera una respuesta coherente usando GPT-4
5. Retorna la respuesta en tiempo real (streaming)

## 🔧 Configuración Avanzada

### Personalizar el Chunk Size

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,      # Aumentar tamaño de fragmentos
    chunk_overlap=300,    # Aumentar superposición
    add_start_index=True,
)
```

### Cambiar el número de documentos recuperados

```python
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=5)  # Cambiar k=2 a k=5
    # ... resto del código
```

### Usar un modelo diferente

```python
model = init_chat_model("gpt-4-turbo")  # o "gpt-3.5-turbo"
```

## 📊 Características del Sistema

- ✅ **Búsqueda Semántica**: Encuentra información relevante basándose en el significado, no solo palabras clave
- ✅ **Streaming de Respuestas**: Muestra las respuestas en tiempo real a medida que se generan
- ✅ **Contexto Preservado**: Mantiene la coherencia entre múltiples consultas
- ✅ **Escalable**: Pinecone permite escalar a millones de vectores
- ✅ **Modular**: Fácil de extender con nuevas herramientas y fuentes de datos

## 📝 Notas Importantes

### Sobre Pinecone

- El índice debe tener **1024 dimensiones** para coincidir con el modelo de embeddings `text-embedding-3-large`
- Usa la región **us-east-1** (AWS) para mejor rendimiento
- La métrica de similitud es **cosine**

### Sobre los Costos

- **OpenAI**: Cobra por tokens de entrada y salida
  - GPT-4: ~$0.03 por 1K tokens de entrada, ~$0.06 por 1K tokens de salida
  - Embeddings: ~$0.0001 por 1K tokens
- **Pinecone**: Plan gratuito disponible con 1 índice serverless

### Límites y Consideraciones

- El modelo `text-embedding-3-large` tiene un límite de ~8,191 tokens por entrada
- Los chunks deben ser lo suficientemente pequeños para caber en este límite
- GPT-4 tiene un contexto de ~128K tokens

## 🐛 Solución de Problemas

### Error: "Invalid API Key"
- Verifica que tu API key de OpenAI sea válida y esté activa
- Asegúrate de que tu cuenta tenga créditos disponibles
- Recarga las variables de entorno ejecutando la celda 2.1

### Error: "Index not found"
- Verifica que el nombre del índice en `.env` coincida con el índice en Pinecone
- Asegúrate de que el índice esté creado con las especificaciones correctas

### Error: "Dimension mismatch"
- El índice debe tener exactamente 512 dimensiones
- Recrea el índice si es necesario

## 📚 Recursos Adicionales

- [Documentación de LangChain](https://python.langchain.com/)
- [Documentación de Pinecone](https://docs.pinecone.io/)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [Tutorial de RAG](https://python.langchain.com/docs/tutorials/rag/)

## 👨‍💻 Autor

**Diego Alexander Cardena Beltran**  