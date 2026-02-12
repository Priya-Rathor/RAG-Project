from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from config import GOOGLE_API_KEY, MODEL_NAME, TEMPERATURE


def create_rag_agent(vectorstore):
    """
    Create a RAG agent using Gemini AI.
    """
    if vectorstore is None:
        raise ValueError("Vectorstore cannot be None")
    
    # Initialize Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        google_api_key=GOOGLE_API_KEY,
        temperature=TEMPERATURE,
        convert_system_message_to_human=True
    )
    
    # Create retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    
    # Create prompt template
    prompt = ChatPromptTemplate.from_messages([
        ("system", 
         "You are an intelligent research assistant with access to a document database. "
         "Use the provided context to answer questions accurately and comprehensively. "
         "If the context doesn't contain enough information to answer the question, "
         "say so clearly. Always cite relevant information from the context.\n\n"
         "Context: {context}"),
        ("human", "{question}")
    ])
    
    # Format retrieved documents
    def format_docs(docs):
        if not docs:
            return "No relevant documents found."
        return "\n\n".join([
            f"Document {i+1} (Source: {doc.metadata.get('source', 'Unknown')}):\n{doc.page_content}" 
            for i, doc in enumerate(docs)
        ])
    
    # Create RAG chain
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain


def query_with_agent(agent_chain, question):
    """
    Query the RAG agent with a question.
    """
    try:
        response = agent_chain.invoke(question)
        return response
    except Exception as e:
        return f"❌ Error querying agent: {str(e)}"