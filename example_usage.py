"""
Example Usage of Land Due Diligence RAG System
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from app import LandDueDiligenceRAG

def example_usage():
    """Example workflow"""
    
    # Initialize system
    print("=" * 60)
    print("Land Due Diligence RAG - Example Usage")
    print("=" * 60)
    
    rag = LandDueDiligenceRAG()
    
    # Example 1: Ingest documents
    print("\n[Example 1] Ingesting Documents")
    print("-" * 40)
    
    # Uncomment to ingest your PDFs:
    # pdf_files = [
    #     "path/to/ec.pdf",
    #     "path/to/sale_deed.pdf",
    #     "path/to/patta.pdf"
    # ]
    # stats = rag.ingest_documents(pdf_files)
    # print(f"Ingested {stats['successful']} documents")
    # print(f"Total chunks: {stats['total_chunks']}")
    
    print("(Uncomment code to ingest your documents)")
    
    # Example 2: Ask questions
    print("\n[Example 2] Asking Questions")
    print("-" * 40)
    
    # Uncomment after ingesting documents:
    # result = rag.ask(
    #     question="List all mortgages on Survey Number 311/4B",
    #     top_k=6
    # )
    # print(f"Answer: {result['answer']['answer_text']}")
    # print(f"Sources: {len(result['answer']['sources_used'])}")
    
    print("(Uncomment code after ingesting documents)")
    
    # Example 3: Full analysis
    print("\n[Example 3] Full Due Diligence Analysis")
    print("-" * 40)
    
    # Uncomment after ingesting documents:
    # analysis = rag.analyze_full(
    #     property_key="Survey:311/4B Village:Thiruvanmiyur"
    # )
    # print(f"Risk Level: {analysis['overall_risk']}")
    # print(f"Issues Found: {len(analysis['issues'])}")
    
    print("(Uncomment code after ingesting documents)")
    
    print("\n" + "=" * 60)
    print("See README.md for complete documentation")
    print("=" * 60)

if __name__ == "__main__":
    example_usage()
