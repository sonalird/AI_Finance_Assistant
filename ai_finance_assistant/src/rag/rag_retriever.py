from chromadb import Client
from chromadb.utils import embedding_functions
import logging
import chromadb

class RAGRetriever:
    """
    Common RAG retriever for all agents. Handles ChromaDB collection setup and document retrieval.
    """
    def __init__(self, name, model_name=None):
        self.chroma_client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.chroma_client.get_or_create_collection(
            name="web_documents",
            embedding_function=embedding_functions.DefaultEmbeddingFunction()
        )
        self.logger = logging.getLogger(f"RAGRetriever-{name}")
        if not self.logger.hasHandlers():
            logging.basicConfig(level=logging.INFO)
        # Only count documents after collection is initialized
        self.document_count = self.count_documents()

    def retrieve(self, query, n_results=3, filter_dict=None):
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=filter_dict
            )
          
            docs = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            return docs, metadatas
        except Exception as e:
            self.logger.error(f"RAGRetriever error: {e}")
            return [], []

    def count_documents(self):
        """Return the number of documents in the collection."""
        try:
            return self.collection.count()
        except Exception as e:
            self.logger.error(f"Error counting documents: {e}")
            return 0

