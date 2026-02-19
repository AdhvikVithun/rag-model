"""
Land Due Diligence RAG System
Main Application Entry Point
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config.settings import get_config, AppConfig
from ingestion import PDFExtractor, DocumentClassifier, DocumentChunker, DocumentIndexer
from retrieval import HybridRetriever
from answer_engine import LLMClient, AnswerGenerator
from legal_logic import LegalRulesEngine

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class LandDueDiligenceRAG:
    """
    Main RAG system for Land Due Diligence
    
    Two-engine architecture:
    1. Retrieval Engine (fast + accurate) - hybrid vector/BM25 search
    2. Answer Engine (gpt-oss:20b) - strict grounding with citations
    """
    
    def __init__(self, config: Optional[AppConfig] = None):
        """
        Initialize the RAG system
        
        Args:
            config: Optional configuration (uses defaults if not provided)
        """
        self.config = config or get_config()
        
        logger.info("Initializing Land Due Diligence RAG System...")
        
        # Initialize components
        self.pdf_extractor = PDFExtractor()
        self.doc_classifier = DocumentClassifier()
        self.chunker = DocumentChunker(
            max_chunk_size=self.config.chunking.max_chunk_size,
            chunk_overlap=self.config.chunking.chunk_overlap
        )
        self.indexer = DocumentIndexer(
            embedding_config=self.config.embedding,
            storage_config=self.config.storage
        )
        
        # Retrieval and answer components (lazy init)
        self._retriever: Optional[HybridRetriever] = None
        self._llm_client: Optional[LLMClient] = None
        self._answer_generator: Optional[AnswerGenerator] = None
        self._rules_engine: Optional[LegalRulesEngine] = None
        
        logger.info("RAG System initialized")
    
    @property
    def retriever(self) -> HybridRetriever:
        """Get or create retriever"""
        if self._retriever is None:
            self._retriever = HybridRetriever(
                indexer=self.indexer,
                config=self.config.retrieval
            )
        return self._retriever
    
    @property
    def llm_client(self) -> LLMClient:
        """Get or create LLM client"""
        if self._llm_client is None:
            self._llm_client = LLMClient(config=self.config.llm)
        return self._llm_client
    
    @property
    def answer_generator(self) -> AnswerGenerator:
        """Get or create answer generator"""
        if self._answer_generator is None:
            self._answer_generator = AnswerGenerator(
                retriever=self.retriever,
                llm_client=self.llm_client
            )
        return self._answer_generator
    
    @property
    def rules_engine(self) -> LegalRulesEngine:
        """Get or create rules engine"""
        if self._rules_engine is None:
            self._rules_engine = LegalRulesEngine()
        return self._rules_engine
    
    def ingest_documents(self, 
                         pdf_paths: List[str],
                         verbose: bool = True) -> Dict:
        """
        Ingest PDF documents into the system
        
        Args:
            pdf_paths: List of paths to PDF files
            verbose: Print progress
            
        Returns:
            Dict with ingestion statistics
        """
        logger.info(f"Ingesting {len(pdf_paths)} documents...")
        
        stats = {
            "total_docs": len(pdf_paths),
            "successful": 0,
            "failed": 0,
            "total_pages": 0,
            "total_chunks": 0
        }
        
        all_chunks = []
        
        for i, pdf_path in enumerate(pdf_paths, 1):
            try:
                # Extract text
                if verbose:
                    print(f"[{i}/{len(pdf_paths)}] Processing: {Path(pdf_path).name}")
                
                import time
                start_time = time.time()
                extracted = self.pdf_extractor.extract(pdf_path)
                extract_time = time.time() - start_time
                stats["total_pages"] += extracted.total_pages
                
                # Classify document
                classification = self.doc_classifier.classify(extracted.full_text)
                
                if verbose:
                    print(f"  ✓ Extracted {extracted.total_pages} pages in {extract_time:.1f}s ({extracted.extraction_method})")
                    print(f"  Type: {classification.doc_type.value} (confidence: {classification.confidence:.2f})")
                
                # Create page text mapping
                page_texts = {p.page_number: p.raw_text for p in extracted.pages}
                
                # Chunk document
                chunk_start = time.time()
                chunks = self.chunker.chunk_document(
                    text=extracted.full_text,
                    doc_id=Path(pdf_path).stem,
                    doc_type=classification.doc_type,
                    page_texts=page_texts,
                    metadata=classification.metadata
                )
                chunk_time = time.time() - chunk_start
                
                all_chunks.extend(chunks)
                stats["successful"] += 1
                
                if verbose:
                    print(f"  ✓ Created {len(chunks)} chunks in {chunk_time:.1f}s")
                
            except Exception as e:
                logger.error(f"Failed to ingest {pdf_path}: {e}")
                stats["failed"] += 1
                if verbose:
                    print(f"  ERROR: {e}")
        
        # Index all chunks
        if all_chunks:
            if verbose:
                print(f"\n📊 Indexing {len(all_chunks)} chunks...")
            
            index_start = time.time()
            self.indexer.index_chunks(all_chunks)
            self.indexer.save()
            index_time = time.time() - index_start
            stats["total_chunks"] = len(all_chunks)
            
            if verbose:
                print(f"✓ Indexing complete in {index_time:.1f}s!")
                print(f"\n📈 Summary: {stats['successful']}/{stats['total_docs']} docs, {stats['total_pages']} pages, {stats['total_chunks']} chunks")
        
        return stats
    
    def load_index(self) -> bool:
        """
        Load existing index from disk
        
        Returns:
            True if loaded successfully
        """
        return self.indexer.load()
    
    def ask(self, 
            question: str,
            top_k: int = 6,
            property_key: Optional[str] = None) -> Dict:
        """
        Ask a question about the documents
        
        Args:
            question: User's question
            top_k: Number of evidence chunks to use
            property_key: Optional property filter
            
        Returns:
            Dict with answer and evidence
        """
        result = self.answer_generator.answer(
            question=question,
            top_k=top_k,
            property_key=property_key
        )
        
        return {
            "question": result.question,
            "answer": result.answer_text,
            "not_found": result.not_found,
            "confidence": result.confidence,
            "citations": [
                {"doc": c.doc_id, "page": c.page, "chunk": c.chunk_id}
                for c in result.citations
            ],
            "sources": [
                {
                    "id": chunk.chunk_id,
                    "content": chunk.content[:200],
                    "doc_id": chunk.doc_id,
                    "page": chunk.page_number,
                    "start_line": chunk.start_line,
                    "chunk_type": chunk.chunk_type
                }
                for chunk in result.sources_used[:5]
            ],
            "warnings": result.warnings,
            "generation_time": result.generation_time
        }
    
    def analyze_encumbrances(self, property_key: Optional[str] = None) -> Dict:
        """
        Analyze encumbrance/mortgage status
        
        Returns:
            Dict with encumbrance analysis
        """
        # Get all relevant chunks
        if property_key:
            chunks = self.indexer.get_chunks_by_property_key(property_key)
        else:
            chunks = self.indexer.chunks
        
        analysis = self.rules_engine.encumbrance_analyzer.analyze(chunks)
        
        return {
            "total_mortgages": len(analysis.mortgages),
            "active": len(analysis.active_mortgages),
            "released": len(analysis.released_mortgages),
            "unclear": len(analysis.unclear_mortgages),
            "has_active_mortgage": analysis.has_active_mortgage,
            "risk_level": analysis.risk_level,
            "mortgages": [
                {
                    "doc_no": m.doc_no,
                    "date": m.date,
                    "status": m.status.value,
                    "mortgagee": m.mortgagee
                }
                for m in analysis.mortgages
            ],
            "warnings": analysis.warnings,
            "report": self.rules_engine.encumbrance_analyzer.format_report(analysis)
        }
    
    def validate_ownership_chain(self, property_key: Optional[str] = None) -> Dict:
        """
        Validate ownership chain
        
        Returns:
            Dict with chain validation results
        """
        # Get all relevant chunks
        if property_key:
            chunks = self.indexer.get_chunks_by_property_key(property_key)
        else:
            chunks = self.indexer.chunks
        
        result = self.rules_engine.chain_validator.validate_chain(chunks)
        
        return {
            "chain_status": result.chain_status.value,
            "is_valid": result.is_valid,
            "total_transfers": len(result.transfers),
            "breaks": len(result.breaks),
            "current_owner": result.current_owner,
            "original_owner": result.original_owner,
            "transfers": [
                {
                    "doc_no": t.doc_no,
                    "date": t.date,
                    "from": t.from_owner,
                    "to": t.to_owner,
                    "type": t.transfer_type.value
                }
                for t in result.transfers
            ],
            "break_details": result.breaks,
            "warnings": result.warnings,
            "recommendations": result.recommendations,
            "report": self.rules_engine.chain_validator.format_report(result)
        }
    
    def run_due_diligence(self, property_key: Optional[str] = None) -> Dict:
        """
        Run complete due diligence analysis
        
        Returns:
            Dict with complete analysis
        """
        # Get all relevant chunks
        if property_key:
            chunks = self.indexer.get_chunks_by_property_key(property_key)
        else:
            chunks = self.indexer.chunks
        
        report = self.rules_engine.analyze_property(chunks, property_key)
        transaction_check = self.rules_engine.validate_for_transaction(report)
        
        return {
            "overall_risk": report.overall_risk.value,
            "executive_summary": report.executive_summary,
            "clear_to_proceed": transaction_check["clear_to_proceed"],
            "blockers": transaction_check["blockers"],
            "action_items": transaction_check["action_items"],
            "issues_count": len(report.issues),
            "issues": [
                {
                    "category": i.category.value,
                    "severity": i.severity.value,
                    "title": i.title,
                    "description": i.description,
                    "recommendation": i.recommendation
                }
                for i in report.issues
            ],
            "recommendations": report.recommendations,
            "requires_legal_opinion": report.requires_legal_opinion,
            "additional_docs_needed": report.additional_docs_needed,
            "full_report": self.rules_engine.format_full_report(report)
        }
    
    def health_check(self) -> Dict:
        """
        Check system health
        
        Returns:
            Dict with health status
        """
        status = {
            "index_loaded": len(self.indexer.chunks) > 0,
            "chunks_count": len(self.indexer.chunks),
            "property_keys": list(self.indexer.property_key_to_chunks.keys()),
            "llm_status": "not_checked"
        }
        
        try:
            llm_health = self.llm_client.health_check()
            status["llm_status"] = llm_health["status"]
            status["llm_details"] = llm_health
        except Exception as e:
            status["llm_status"] = "error"
            status["llm_error"] = str(e)
        
        return status


def main():
    """CLI entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Land Due Diligence RAG System"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Ingest command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest PDF documents")
    ingest_parser.add_argument("files", nargs="+", help="PDF files to ingest")
    
    # Ask command
    ask_parser = subparsers.add_parser("ask", help="Ask a question")
    ask_parser.add_argument("question", help="Question to ask")
    ask_parser.add_argument("--property", "-p", help="Property key filter")
    
    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Run analysis")
    analyze_parser.add_argument(
        "type", 
        choices=["encumbrance", "chain", "full"],
        help="Type of analysis"
    )
    analyze_parser.add_argument("--property", "-p", help="Property key filter")
    
    # Health command
    subparsers.add_parser("health", help="Check system health")
    
    args = parser.parse_args()
    
    # Initialize system
    rag = LandDueDiligenceRAG()
    
    if args.command == "ingest":
        stats = rag.ingest_documents(args.files)
        print(f"\nIngestion complete:")
        print(f"  Successful: {stats['successful']}/{stats['total_docs']}")
        print(f"  Total chunks: {stats['total_chunks']}")
        
    elif args.command == "ask":
        if not rag.load_index():
            print("Error: No index found. Run 'ingest' first.")
            return
        
        result = rag.ask(args.question, property_key=args.property)
        
        print(f"\nQuestion: {result['question']}")
        print(f"\nAnswer:\n{result['answer']}")
        print(f"\nConfidence: {result['confidence']}")
        
        if result['warnings']:
            print(f"\nWarnings:")
            for w in result['warnings']:
                print(f"  • {w}")
        
    elif args.command == "analyze":
        if not rag.load_index():
            print("Error: No index found. Run 'ingest' first.")
            return
        
        if args.type == "encumbrance":
            result = rag.analyze_encumbrances(args.property)
            print(result['report'])
            
        elif args.type == "chain":
            result = rag.validate_ownership_chain(args.property)
            print(result['report'])
            
        elif args.type == "full":
            result = rag.run_due_diligence(args.property)
            print(result['full_report'])
    
    elif args.command == "health":
        status = rag.health_check()
        print("System Health:")
        for key, value in status.items():
            print(f"  {key}: {value}")
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
