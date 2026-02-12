import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
DOCUMENTS_DIR = "documents"
VECTOR_DB_DIR = "vector_db"
MODEL_NAME = "gemini-2.5-flash"  
EMBEDDING_MODEL = "gemini-embedding-001"
TEMPERATURE = 0.0