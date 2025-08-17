import asyncio
import logging

from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from graph.display_handler import visualize_graph

logger = logging.getLogger(__name__)

async def extract_graph_data(text: str, graph_transformer) -> list:
    """
    Asynchronously extract graph structure from text.
    """
    documents = [Document(page_content=text)]
    try:
        graph_docs = await graph_transformer.aconvert_to_graph_documents(documents)
        return graph_docs
    except Exception as e:
        logger.error(f"Failed to extract graph data: {e}")
        raise

def generate_knowledge_graph(text: str, selected_model: str):
    """
    Generate a knowledge graph using Ollama.
    """
    if not selected_model:
        selected_model = "gemma"
        logger.warning("No model selected. Falling back to 'gemma'.")

    try:
        llm = ChatOllama(temperature=0, model=selected_model)
        graph_transformer = LLMGraphTransformer(
            llm=llm,     
            prompt=PromptTemplate.from_template(
                                                """# Knowledge Graph Extraction
                                                    Your task is to extract entities and relationships from the text.
                                                    Return a single JSON object with "nodes" and "relationships".
                                                    
                                                    Example of the expected format:
                                                    Nodes: {{"id": "Alice", "type": "Person", "properties": {{"name": "Alice Johnson"}}}}
                                                    Relationships: {{"source": "Alice", "target": "Bob", "type": "KNOWS"}}

                                                    Only return the JSON object. No explanations.

                                                    Text:
                                                    {input}
                                                """)
        )
        
        # Use asyncio.get_event_loop() to avoid nested run()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # If already in an async context, await directly (not possible here, so warn)
            logger.warning("Running in async loop; consider using async version.")
            graph_documents = asyncio.run(extract_graph_data(text, graph_transformer))
        else:
            graph_documents = asyncio.run(extract_graph_data(text, graph_transformer))

        return visualize_graph(graph_documents)

    except Exception as e:
        logger.error(f"Graph generation failed: {e}")
        raise