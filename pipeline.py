from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import DOCUMENTS_DIR, VECTOR_DB_DIR, GOOGLE_API_KEY, EMBEDDING_MODEL
import os
import shutil


def build_knowledge_base(force_rebuild=False):
    """Build vector database from documents."""
    
    # Create embeddings instance with correct model
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
            task_type="retrieval_document"
        )
        print(f"✓ Using embedding model: {EMBEDDING_MODEL}")
    except Exception as e:
        print(f"❌ Error initializing embeddings: {e}")
        return None
    
    # If force rebuild, delete existing database
    if force_rebuild and os.path.exists(VECTOR_DB_DIR):
        print("Deleting existing vector database...")
        shutil.rmtree(VECTOR_DB_DIR)
    
    # Check if we should load existing database
    if os.path.exists(VECTOR_DB_DIR) and os.listdir(VECTOR_DB_DIR) and not force_rebuild:
        print("Loading existing vector database...")
        try:
            vectorstore = Chroma(
                persist_directory=VECTOR_DB_DIR,
                embedding_function=embeddings
            )
            # Test if it has documents
            test_results = vectorstore.similarity_search("test", k=1)
            if test_results:
                print(f"✓ Loaded existing database with documents")
                return vectorstore
            else:
                print("Existing database is empty, rebuilding...")
        except Exception as e:
            print(f"Error loading existing database: {e}")
            print("Rebuilding from scratch...")
    
    # Load documents
    documents = []
    
    if not os.path.exists(DOCUMENTS_DIR):
        os.makedirs(DOCUMENTS_DIR)
        print(f"Created {DOCUMENTS_DIR} folder. Please add PDF files.")
        return None
    
    # Load all PDF documents
    pdf_files = [f for f in os.listdir(DOCUMENTS_DIR) if f.endswith('.pdf')]
    
    if not pdf_files:
        print(f"No PDF files found in {DOCUMENTS_DIR}")
        return None
    
    for filename in pdf_files:
        file_path = os.path.join(DOCUMENTS_DIR, filename)
        print(f"Loading: {filename}")
        try:
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
        except Exception as e:
            print(f"Error loading {filename}: {e}")
    
    if not documents:
        print("No documents could be loaded")
        return None
    
    print(f"✓ Loaded {len(documents)} pages from {len(pdf_files)} PDF(s)")
    
    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✓ Created {len(chunks)} chunks")
    
    # Create new vector store with batching to avoid rate limits
    print("Creating new vector database (this may take a minute)...")
    try:
        # Process in smaller batches to avoid API rate limits
        batch_size = 100
        all_vectorstores = []
        
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            print(f"  Processing batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1} ({len(batch)} chunks)...")
            
            if i == 0:
                # Create initial vectorstore
                vectorstore = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    persist_directory=VECTOR_DB_DIR
                )
            else:
                # Add to existing vectorstore
                vectorstore.add_documents(batch)
        
        print("✓ Vector database created successfully")
        print(f"✓ Total documents in database: {len(chunks)}")
        return vectorstore
        
    except Exception as e:
        print(f"❌ Error creating vector database: {e}")
        print("\nTroubleshooting tips:")
        print("1. Check your GOOGLE_API_KEY in .env file")
        print("2. Verify your API key at https://makersuite.google.com/app/apikey")
        print("3. Make sure the Gemini API is enabled for your account")
        return None