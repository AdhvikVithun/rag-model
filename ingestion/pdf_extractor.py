"""
PDF Text Extraction Module
Handles both native PDFs and scanned documents with OCR
"""

import hashlib
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import pdfplumber
from PIL import Image
import pytesseract

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """Content extracted from a single page"""
    page_number: int
    raw_text: str
    is_scanned: bool
    confidence: float = 1.0
    tables: List[List[List[str]]] = field(default_factory=list)


@dataclass
class ExtractedDocument:
    """Complete extracted document"""
    file_path: str
    doc_hash: str
    total_pages: int
    pages: List[PageContent]
    extraction_method: str  # "native" or "ocr"
    
    @property
    def full_text(self) -> str:
        return "\n\n".join([p.raw_text for p in self.pages])


class PDFExtractor:
    """
    Extracts text from PDFs using multiple methods:
    1. Native text extraction (pdfplumber)
    2. OCR for scanned documents (Tesseract)
    """
    
    def __init__(self, 
                 tesseract_path: Optional[str] = None,
                 ocr_languages: str = "eng+tam"):  # English + Tamil
        """
        Initialize PDF extractor
        
        Args:
            tesseract_path: Path to tesseract executable
            ocr_languages: Languages for OCR (e.g., "eng+tam" for English + Tamil)
        """
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        self.ocr_languages = ocr_languages
        
    def compute_doc_hash(self, file_path: Path) -> str:
        """Compute SHA256 hash of document for deduplication"""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    
    def _is_scanned_page(self, page_text: str, page_images: int) -> bool:
        """
        Determine if a page is scanned (image-based) vs native text
        
        Args:
            page_text: Extracted text from page
            page_images: Number of images on the page
            
        Returns:
            True if page appears to be scanned
        """
        # If very little text but has images, likely scanned
        text_length = len(page_text.strip())
        if text_length < 50 and page_images > 0:
            return True
        # If text is mostly garbled/unreadable characters
        if text_length > 0:
            readable_ratio = sum(c.isalnum() or c.isspace() for c in page_text) / text_length
            if readable_ratio < 0.5:
                return True
        return False
    
    def _extract_native_text(self, pdf_path: Path) -> Tuple[List[PageContent], bool]:
        """
        Extract text using pdfplumber (for native PDFs)
        
        Returns:
            Tuple of (pages, needs_ocr)
        """
        pages = []
        needs_ocr = False
        
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, 1):
                text = page.extract_text() or ""
                
                # Extract tables
                tables = page.extract_tables() or []
                
                # Check if this page needs OCR
                images = page.images or []
                is_scanned = self._is_scanned_page(text, len(images))
                
                if is_scanned:
                    needs_ocr = True
                
                pages.append(PageContent(
                    page_number=page_num,
                    raw_text=text,
                    is_scanned=is_scanned,
                    tables=tables
                ))
                
        return pages, needs_ocr
    
    def _extract_with_ocr(self, pdf_path: Path) -> List[PageContent]:
        """
        Extract text using OCR (for scanned documents)
        """
        pages = []
        doc = fitz.open(pdf_path)
        
        for page_num, page in enumerate(doc, 1):
            # Render page to image
            pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5))  # 1.5x zoom (balanced speed/quality)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Run OCR
            try:
                ocr_result = pytesseract.image_to_data(
                    img, 
                    lang=self.ocr_languages,
                    output_type=pytesseract.Output.DICT
                )
                
                # Reconstruct text with confidence
                text_parts = []
                confidences = []
                for i, word in enumerate(ocr_result['text']):
                    if word.strip():
                        text_parts.append(word)
                        conf = ocr_result['conf'][i]
                        if conf != -1:
                            confidences.append(conf)
                
                text = " ".join(text_parts)
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
                
                pages.append(PageContent(
                    page_number=page_num,
                    raw_text=text,
                    is_scanned=True,
                    confidence=avg_confidence / 100.0
                ))
                
            except Exception as e:
                logger.error(f"OCR failed for page {page_num}: {e}")
                pages.append(PageContent(
                    page_number=page_num,
                    raw_text="",
                    is_scanned=True,
                    confidence=0.0
                ))
        
        doc.close()
        return pages
    
    def extract(self, pdf_path: str | Path) -> ExtractedDocument:
        """
        Extract text from a PDF document
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            ExtractedDocument with all extracted content
        """
        pdf_path = Path(pdf_path)
        
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        doc_hash = self.compute_doc_hash(pdf_path)
        
        # First try native extraction
        pages, needs_ocr = self._extract_native_text(pdf_path)
        
        # If OCR is needed, process scanned pages
        if needs_ocr:
            logger.info(f"Document {pdf_path.name} contains scanned pages, running OCR...")
            ocr_pages = self._extract_with_ocr(pdf_path)
            
            # Merge: use OCR for scanned pages, native for others
            for i, page in enumerate(pages):
                if page.is_scanned and i < len(ocr_pages):
                    pages[i] = ocr_pages[i]
        
        return ExtractedDocument(
            file_path=str(pdf_path),
            doc_hash=doc_hash,
            total_pages=len(pages),
            pages=pages,
            extraction_method="ocr" if needs_ocr else "native"
        )
    
    def extract_batch(self, pdf_paths: List[str | Path]) -> List[ExtractedDocument]:
        """Extract text from multiple PDFs"""
        results = []
        for path in pdf_paths:
            try:
                result = self.extract(path)
                results.append(result)
                logger.info(f"Extracted {result.total_pages} pages from {Path(path).name}")
            except Exception as e:
                logger.error(f"Failed to extract {path}: {e}")
        return results
