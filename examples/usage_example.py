"""
Example Usage Script
Demonstrates how to use the Land Due Diligence RAG System
"""

from pathlib import Path
import json

# Import the main RAG system
from app import LandDueDiligenceRAG


def example_ingest_and_query():
    """Example: Ingest documents and ask questions"""
    
    # Initialize the RAG system
    print("Initializing RAG system...")
    rag = LandDueDiligenceRAG()
    
    # Example: Ingest PDF documents
    # Replace these with actual file paths
    sample_docs = [
        # "path/to/ec_document.pdf",
        # "path/to/sale_deed.pdf",
        # "path/to/patta.pdf",
    ]
    
    if sample_docs:
        print("\n1. Ingesting documents...")
        stats = rag.ingest_documents(sample_docs)
        print(f"   Ingested {stats['successful']} documents, {stats['total_chunks']} chunks")
    else:
        # Try loading existing index
        print("\n1. Loading existing index...")
        if rag.load_index():
            print(f"   Loaded {len(rag.indexer.chunks)} chunks")
        else:
            print("   No documents found. Please add PDF paths to sample_docs list.")
            return
    
    # Example queries
    print("\n2. Asking questions...")
    
    questions = [
        "How many encumbrance entries are there?",
        "What is the survey number of the property?",
        "List all mortgage entries",
        "Who is the current owner?",
        "Are there any pending encumbrances?",
    ]
    
    for question in questions:
        print(f"\n   Q: {question}")
        result = rag.ask(question)
        print(f"   A: {result['answer'][:200]}...")
        print(f"   Confidence: {result['confidence']}")
    
    # Example: Encumbrance Analysis
    print("\n3. Running encumbrance analysis...")
    analysis = rag.analyze_encumbrances()
    print(f"   Total mortgages: {analysis['total_mortgages']}")
    print(f"   Active: {analysis['active']}")
    print(f"   Released: {analysis['released']}")
    print(f"   Risk level: {analysis['risk_level']}")
    
    # Example: Chain Validation
    print("\n4. Validating ownership chain...")
    chain = rag.validate_ownership_chain()
    print(f"   Chain status: {chain['chain_status']}")
    print(f"   Total transfers: {chain['total_transfers']}")
    print(f"   Chain breaks: {chain['breaks']}")
    if chain['current_owner']:
        print(f"   Current owner: {chain['current_owner']}")
    
    # Example: Full Due Diligence
    print("\n5. Running full due diligence...")
    report = rag.run_due_diligence()
    print(f"   Overall risk: {report['overall_risk']}")
    print(f"   Clear to proceed: {report['clear_to_proceed']}")
    if report['blockers']:
        print(f"   Blockers: {report['blockers']}")
    print(f"\n   Executive Summary:")
    print(f"   {report['executive_summary']}")


def example_api_usage():
    """Example: Using the API endpoints"""
    import requests
    
    BASE_URL = "http://localhost:8000"
    
    # Check health
    print("Checking API health...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Health: {response.json()}")
    
    # Upload documents
    print("\nUploading documents...")
    files = [
        ('files', ('ec.pdf', open('path/to/ec.pdf', 'rb'), 'application/pdf')),
    ]
    response = requests.post(f"{BASE_URL}/ingest", files=files)
    print(f"Ingest result: {response.json()}")
    
    # Ask a question
    print("\nAsking a question...")
    response = requests.post(f"{BASE_URL}/ask", json={
        "question": "How many mortgage entries exist?",
        "top_k": 6
    })
    print(f"Answer: {response.json()['answer']}")
    
    # Run analysis
    print("\nRunning analysis...")
    response = requests.post(f"{BASE_URL}/analyze/full")
    result = response.json()
    print(f"Risk: {result['overall_risk']}")
    print(f"Summary: {result['executive_summary']}")


def example_custom_config():
    """Example: Using custom configuration"""
    from config.settings import (
        AppConfig, EmbeddingConfig, LLMConfig, RetrievalConfig
    )
    
    # Custom configuration
    config = AppConfig(
        embedding=EmbeddingConfig(
            model_name="BAAI/bge-m3",  # Multilingual
            device="cuda",  # Use GPU
        ),
        llm=LLMConfig(
            model_name="gpt-oss:20b",
            api_base="http://localhost:11434",  # Ollama
            api_type="ollama",
            temperature=0.0,  # Deterministic
        ),
        retrieval=RetrievalConfig(
            vector_top_k=20,
            bm25_top_k=20,
            final_top_k=10,
        )
    )
    
    # Initialize with custom config
    rag = LandDueDiligenceRAG(config=config)
    
    return rag


def example_property_filtering():
    """Example: Filtering by property key"""
    
    rag = LandDueDiligenceRAG()
    rag.load_index()
    
    # List all property keys
    property_keys = list(rag.retriever.get_all_property_keys())
    print(f"Found {len(property_keys)} property keys:")
    for key in property_keys[:5]:
        print(f"  - {key}")
    
    # Query for specific property
    if property_keys:
        property_key = property_keys[0]
        print(f"\nQuerying for property: {property_key}")
        
        result = rag.ask(
            "What encumbrances exist?",
            property_key=property_key
        )
        print(f"Answer: {result['answer']}")


if __name__ == "__main__":
    print("=" * 60)
    print("Land Due Diligence RAG System - Examples")
    print("=" * 60)
    
    example_ingest_and_query()
    
    # Uncomment to run other examples:
    # example_api_usage()
    # example_custom_config()
    # example_property_filtering()
