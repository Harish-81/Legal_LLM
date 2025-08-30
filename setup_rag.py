# setup_rag_database.py
# RUN THIS FIRST to create your RAG database

import json
import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
import torch

def create_rag_database(json_file_path, persist_directory="./rag_db"):
    """Create RAG database from your QA JSON file"""
    
    print("Setting up RAG Database...")
    print(f"Will save to: {persist_directory}")
    
    # Create directory
    os.makedirs(persist_directory, exist_ok=True)
    
    # Load your QA data
    print("Loading QA data...")
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            qa_data = json.load(f)
        print(f"Loaded {len(qa_data)} QA pairs")
    except FileNotFoundError:
        print(f"Error: Could not find {json_file_path}")
        print("Make sure your JSON file exists in the current directory")
        return False
    
    # Convert to documents
    print("Converting QA pairs to documents...")
    documents = []
    for i, qa in enumerate(qa_data):
        content = f"Question: {qa['question']}\nAnswer: {qa['answer']}"
        doc = Document(
            page_content=content,
            metadata={
                "question": qa["question"],
                "answer": qa["answer"],
                "id": i
            }
        )
        documents.append(doc)
    
    print(f"Created {len(documents)} documents")
    
    # Initialize embeddings
    print("Loading embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cuda' if torch.cuda.is_available() else 'cpu'}
    )
    print("Embedding model loaded")
    
    # Create and save ChromaDB
    print("Creating and saving vector database...")
    print("This may take a few minutes depending on your dataset size...")
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name="qa_knowledge_base"
    )
    
    print("Vector database created and saved!")
    
    # Save metadata
    print("Saving metadata...")
    metadata = {
        "num_documents": len(documents),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "language_model": "EleutherAI/gpt-neo-1.3B",
        "collection_name": "qa_knowledge_base",
        "json_file_used": json_file_path,
        "created_successfully": True
    }
    
    with open(f"{persist_directory}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    print("Metadata saved!")
    
    # Test the database
    print("Testing database...")
    try:
        test_results = vectorstore.similarity_search("test", k=1)
        if test_results:
            print("Database test successful!")
            print(f"Database ready with {len(documents)} documents")
            print(f"Saved to: {os.path.abspath(persist_directory)}")
            return True
        else:
            print(" Database created but no results in test query")
            return False
    except Exception as e:
        print(f" Database test failed: {e}")
        return False

def main():
    print(" RAG Database Setup Script")
    print("="*50)
    
    # CHANGE THIS to your JSON file name
    json_file_path = "constitution_qa.json"  # <-- UPDATE THIS
    
    # Check if JSON file exists
    if not os.path.exists(json_file_path):
        print(f" JSON file not found: {json_file_path}")
        print("\n Available files in current directory:")
        json_files = [f for f in os.listdir(".") if f.endswith('.json')]
        if json_files:
            for f in json_files:
                print(f"   📄 {f}")
            print(f"\n🔧 Update line 83 in this script with your correct filename")
        else:
            print("   No JSON files found!")
            print("   📝 Create your QA JSON file first")
        return
    
    # Create the database
    success = create_rag_database(json_file_path)
    
    

if __name__ == "__main__":
    main()