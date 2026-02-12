from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from config import GOOGLE_API_KEY
import os

def test_api():
    """Test Gemini API connectivity and available models."""
    
    print("Testing Gemini API...")
    print(f"API Key present: {'Yes' if GOOGLE_API_KEY else 'No'}")
    print(f"API Key (first 10 chars): {GOOGLE_API_KEY[:10] if GOOGLE_API_KEY else 'None'}...")
    
    # Test different embedding models
    embedding_models = [
        "gemini-embedding-001",
        "models/embedding-001",
        "models/text-embedding-004"
    ]
    
    for model_name in embedding_models:
        print(f"\nTesting embedding model: {model_name}")
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model=model_name,
                google_api_key=GOOGLE_API_KEY
            )
            
            # Try to embed a simple text
            test_text = "This is a test."
            result = embeddings.embed_query(test_text)
            print(f"✓ {model_name} works! Vector dimension: {len(result)}")
            
        except Exception as e:
            print(f"✗ {model_name} failed: {str(e)[:100]}")
    
    # Test LLM
    print("\nTesting Gemini LLM...")
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GOOGLE_API_KEY
        )
        response = llm.invoke("Say hello in one word")
        print(f"✓ LLM works! Response: {response.content}")
    except Exception as e:
        print(f"✗ LLM failed: {e}")

if __name__ == "__main__":
    test_api()