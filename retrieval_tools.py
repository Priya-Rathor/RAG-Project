from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.tools import Tool
from config import VECTOR_DB_DIR, GOOGLE_API_KEY, EMBEDDING_MODEL


class RetrievalTools:
    """Tools for agent to retrieve information using Gemini embeddings."""
    
    def __init__(self, vectorstore):
        if vectorstore is None:
            raise ValueError("Vectorstore cannot be None")
        self.vectorstore = vectorstore
        self.retrieval_count = 0
    
    def semantic_search(self, query: str, k: int = 3) -> str:
        """Perform semantic search in documents."""
        self.retrieval_count += 1
        try:
            docs = self.vectorstore.similarity_search(query, k=k)
            
            if not docs:
                return "No relevant documents found."
            
            result = []
            for i, doc in enumerate(docs):
                source = doc.metadata.get('source', 'Unknown')
                page = doc.metadata.get('page', 'N/A')
                result.append(f"Document {i+1} (Source: {source}, Page: {page}):\n{doc.page_content}")
            
            return "\n\n".join(result)
        except Exception as e:
            return f"Error during search: {str(e)}"
    
    def keyword_search(self, query: str, k: int = 3) -> str:
        """Perform keyword-based search."""
        self.retrieval_count += 1
        try:
            docs = self.vectorstore.similarity_search(query, k=k)
            
            if not docs:
                return "No relevant documents found."
            
            result = []
            for i, doc in enumerate(docs):
                source = doc.metadata.get('source', 'Unknown')
                page = doc.metadata.get('page', 'N/A')
                result.append(f"Document {i+1} (Source: {source}, Page: {page}):\n{doc.page_content}")
            
            return "\n\n".join(result)
        except Exception as e:
            return f"Error during search: {str(e)}"
    
    def get_retrieval_stats(self) -> str:
        """Get statistics about retrievals."""
        return f"Total retrievals performed: {self.retrieval_count}"
    
    def get_tools(self):
        """Get tools for agent."""
        return [
            Tool(
                name="semantic_search",
                func=self.semantic_search,
                description="Search documents semantically using AI embeddings. "
                           "Use when you need to find information by meaning or concept. "
                           "Input should be a natural language query."
            ),
            Tool(
                name="keyword_search",
                func=self.keyword_search,
                description="Search documents by keywords. "
                           "Use when you need to find specific terms or phrases. "
                           "Input should be keywords or specific terms."
            ),
            Tool(
                name="get_stats",
                func=self.get_retrieval_stats,
                description="Get statistics about document retrievals. "
                           "Use when you want to know how many searches have been performed."
            )
        ]