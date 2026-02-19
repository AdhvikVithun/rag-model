"""
System Initialization Script
Checks prerequisites, installs dependencies, initializes models
"""

import sys
import subprocess
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SystemInitializer:
    """Initialize Land Due Diligence RAG System"""
    
    def __init__(self):
        self.root_dir = Path(__file__).parent
        self.errors = []
        self.warnings = []
        
    def print_header(self, title: str):
        """Print section header"""
        print("\n" + "=" * 70)
        print(f" {title}")
        print("=" * 70)
    
    def check_python_version(self) -> bool:
        """Check Python version >= 3.9"""
        self.print_header("1. Checking Python Version")
        
        version = sys.version_info
        version_str = f"{version.major}.{version.minor}.{version.micro}"
        print(f"Python version: {version_str}")
        
        if version.major < 3 or (version.major == 3 and version.minor < 9):
            print("❌ Python 3.9+ required")
            self.errors.append("Python version too old")
            return False
        
        print("✅ Python version OK")
        return True
    
    def install_dependencies(self) -> bool:
        """Install pip dependencies"""
        self.print_header("2. Installing Python Dependencies")
        
        requirements_file = self.root_dir / "requirements.txt"
        if not requirements_file.exists():
            print("❌ requirements.txt not found")
            self.errors.append("requirements.txt missing")
            return False
        
        print("Installing packages from requirements.txt...")
        print("This may take several minutes...")
        
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", str(requirements_file)],
                capture_output=True,
                text=True,
                timeout=600
            )
            
            if result.returncode == 0:
                print("✅ All dependencies installed successfully")
                return True
            else:
                print(f"❌ Installation failed:")
                print(result.stderr)
                self.errors.append("Dependency installation failed")
                return False
                
        except subprocess.TimeoutExpired:
            print("❌ Installation timed out")
            self.errors.append("Installation timeout")
            return False
        except Exception as e:
            print(f"❌ Installation error: {e}")
            self.errors.append(f"Installation error: {e}")
            return False
    
    def check_ollama(self) -> bool:
        """Check Ollama installation and model"""
        self.print_header("3. Checking Ollama Setup")
        
        # Check if ollama is installed
        try:
            result = subprocess.run(
                ["ollama", "--version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if result.returncode != 0:
                print("❌ Ollama not installed")
                print("   Download from: https://ollama.com/download")
                self.errors.append("Ollama not installed")
                return False
            
            print(f"✅ Ollama installed: {result.stdout.strip()}")
            
        except FileNotFoundError:
            print("❌ Ollama not found in PATH")
            print("   Download from: https://ollama.com/download")
            self.errors.append("Ollama not installed")
            return False
        except Exception as e:
            print(f"⚠️  Could not check Ollama: {e}")
            self.warnings.append(f"Ollama check failed: {e}")
            return False
        
        # Check if gpt-oss:20b is installed
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=10
            )
            
            if "gpt-oss:20b" in result.stdout or "gpt-oss" in result.stdout:
                print("✅ gpt-oss:20b model found")
                return True
            else:
                print("⚠️  gpt-oss:20b not found")
                print("   Run: ollama pull gpt-oss:20b")
                self.warnings.append("gpt-oss:20b not installed")
                return False
                
        except Exception as e:
            print(f"⚠️  Could not check models: {e}")
            self.warnings.append(f"Model check failed: {e}")
            return False
    
    def test_imports(self) -> bool:
        """Test all critical imports"""
        self.print_header("4. Testing Module Imports")
        
        test_imports = [
            ("numpy", "NumPy"),
            ("faiss", "FAISS"),
            ("sentence_transformers", "Sentence Transformers"),
            ("rank_bm25", "BM25"),
            ("fitz", "PyMuPDF"),
            ("pdfplumber", "pdfplumber"),
            ("PIL", "Pillow"),
            ("pytesseract", "pytesseract"),
            ("requests", "requests"),
            ("fastapi", "FastAPI"),
            ("pydantic", "Pydantic"),
        ]
        
        failed = []
        for module, name in test_imports:
            try:
                __import__(module)
                print(f"✅ {name}")
            except ImportError as e:
                print(f"❌ {name} - {e}")
                failed.append(name)
        
        if failed:
            self.errors.append(f"Failed imports: {', '.join(failed)}")
            return False
        
        print("\n✅ All external dependencies OK")
        
        # Test project imports
        print("\nTesting project modules...")
        sys.path.insert(0, str(self.root_dir))
        
        project_imports = [
            ("config.settings", "Config"),
            ("ingestion", "Ingestion"),
            ("retrieval", "Retrieval"),
            ("answer_engine", "Answer Engine"),
            ("legal_logic", "Legal Logic"),
            ("app", "Main App"),
        ]
        
        project_failed = []
        for module, name in project_imports:
            try:
                __import__(module)
                print(f"✅ {name}")
            except Exception as e:
                print(f"❌ {name} - {e}")
                project_failed.append(name)
        
        if project_failed:
            self.errors.append(f"Failed project imports: {', '.join(project_failed)}")
            return False
        
        print("\n✅ All project modules OK")
        return True
    
    def initialize_embedding_model(self) -> bool:
        """Download and initialize embedding model"""
        self.print_header("5. Initializing Embedding Model")
        
        try:
            from sentence_transformers import SentenceTransformer
            
            model_name = "BAAI/bge-m3"
            print(f"Downloading {model_name}...")
            print("This may take several minutes (2.3GB)...")
            
            model = SentenceTransformer(model_name)
            
            # Test embedding
            test_text = "Survey Number 311/4B, Village: Thiruvanmiyur"
            embedding = model.encode(test_text)
            
            print(f"✅ Model loaded successfully")
            print(f"   Dimension: {len(embedding)}")
            print(f"   Model: {model_name}")
            
            return True
            
        except Exception as e:
            print(f"❌ Model initialization failed: {e}")
            self.errors.append(f"Embedding model failed: {e}")
            return False
    
    def verify_directory_structure(self) -> bool:
        """Verify all required directories exist"""
        self.print_header("6. Verifying Directory Structure")
        
        required_dirs = [
            "config",
            "ingestion",
            "retrieval",
            "answer_engine",
            "legal_logic",
            "data",
            "data/raw_docs",
            "data/processed",
            "data/indexes",
            "data/indexes/faiss",
            "data/indexes/bm25",
            "data/metadata",
        ]
        
        missing = []
        for dir_name in required_dirs:
            dir_path = self.root_dir / dir_name
            if dir_path.exists():
                print(f"✅ {dir_name}/")
            else:
                print(f"⚠️  Creating {dir_name}/")
                dir_path.mkdir(parents=True, exist_ok=True)
        
        print("\n✅ Directory structure OK")
        return True
    
    def test_ollama_connection(self) -> bool:
        """Test connection to Ollama server"""
        self.print_header("7. Testing Ollama Connection")
        
        try:
            import requests
            
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            
            if response.status_code == 200:
                print("✅ Ollama server is running")
                
                models = response.json().get("models", [])
                if models:
                    print(f"   Available models: {len(models)}")
                    for model in models:
                        print(f"     - {model.get('name', 'unknown')}")
                
                return True
            else:
                print("⚠️  Ollama server not responding correctly")
                self.warnings.append("Ollama server issue")
                return False
                
        except Exception as e:
            print(f"⚠️  Could not connect to Ollama server: {e}")
            print("   Make sure Ollama is running")
            self.warnings.append("Ollama connection failed")
            return False
    
    def create_quick_start_script(self):
        """Create a quick start script"""
        self.print_header("8. Creating Quick Start Scripts")
        
        # Create test script
        test_script = self.root_dir / "test_system.py"
        test_content = '''"""
Quick Test Script for Land Due Diligence RAG
"""

import sys
from pathlib import Path

# Add to path
sys.path.insert(0, str(Path(__file__).parent))

from app import LandDueDiligenceRAG

def test_system():
    """Test basic system functionality"""
    print("Initializing RAG system...")
    rag = LandDueDiligenceRAG()
    
    print("✓ System initialized")
    
    # Test LLM connection
    print("\\nTesting LLM connection...")
    health = rag.llm_client.health_check()
    print(f"Status: {health.get('status')}")
    print(f"Model: {health.get('model')}")
    print(f"Connected: {health.get('connected')}")
    
    if health.get('latency_ms'):
        print(f"Latency: {health['latency_ms']}ms")
    
    if health.get('status') == 'healthy':
        print("\\n✅ System is ready!")
        print("\\nNext steps:")
        print("  1. Ingest documents: python app.py ingest path/to/*.pdf")
        print("  2. Ask questions: python app.py ask 'Your question'")
        print("  3. Start API: python api_server.py")
    else:
        print("\\n⚠️ System has issues:")
        print(f"   {health.get('error', 'Unknown error')}")

if __name__ == "__main__":
    test_system()
'''
        
        with open(test_script, 'w', encoding='utf-8') as f:
            f.write(test_content)
        
        print(f"✅ Created test_system.py")
        
        # Create example usage script
        example_script = self.root_dir / "example_usage.py"
        example_content = '''"""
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
    print("\\n[Example 1] Ingesting Documents")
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
    print("\\n[Example 2] Asking Questions")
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
    print("\\n[Example 3] Full Due Diligence Analysis")
    print("-" * 40)
    
    # Uncomment after ingesting documents:
    # analysis = rag.analyze_full(
    #     property_key="Survey:311/4B Village:Thiruvanmiyur"
    # )
    # print(f"Risk Level: {analysis['overall_risk']}")
    # print(f"Issues Found: {len(analysis['issues'])}")
    
    print("(Uncomment code after ingesting documents)")
    
    print("\\n" + "=" * 60)
    print("See README.md for complete documentation")
    print("=" * 60)

if __name__ == "__main__":
    example_usage()
'''
        
        with open(example_script, 'w', encoding='utf-8') as f:
            f.write(example_content)
        
        print(f"✅ Created example_usage.py")
    
    def print_summary(self):
        """Print final summary"""
        self.print_header("Initialization Summary")
        
        if not self.errors:
            print("🎉 System initialization SUCCESSFUL!")
            print("\n✅ All components ready:")
            print("   • Python dependencies installed")
            print("   • Ollama configured with gpt-oss:20b")
            print("   • Embedding model (bge-m3) ready")
            print("   • All modules verified")
            print("   • Directory structure created")
            
            print("\n📝 Quick Start:")
            print("   1. Test system: python test_system.py")
            print("   2. Ingest docs: python app.py ingest path/to/*.pdf")
            print("   3. Ask question: python app.py ask 'Your question'")
            print("   4. Start API: python api_server.py")
            
        else:
            print("❌ Initialization completed with ERRORS:")
            for i, error in enumerate(self.errors, 1):
                print(f"   {i}. {error}")
        
        if self.warnings:
            print("\n⚠️  Warnings:")
            for i, warning in enumerate(self.warnings, 1):
                print(f"   {i}. {warning}")
        
        print("\n" + "=" * 70)
    
    def run(self):
        """Run full initialization"""
        print("\n" + "=" * 70)
        print(" Land Due Diligence RAG System - Initialization")
        print("=" * 70)
        
        steps = [
            ("Python Version", self.check_python_version),
            ("Dependencies", self.install_dependencies),
            ("Ollama", self.check_ollama),
            ("Imports", self.test_imports),
            ("Embedding Model", self.initialize_embedding_model),
            ("Directory Structure", self.verify_directory_structure),
            ("Ollama Connection", self.test_ollama_connection),
        ]
        
        for step_name, step_func in steps:
            try:
                step_func()
            except Exception as e:
                logger.error(f"{step_name} failed: {e}")
                self.errors.append(f"{step_name}: {e}")
        
        # Create helper scripts
        try:
            self.create_quick_start_script()
        except Exception as e:
            logger.warning(f"Could not create helper scripts: {e}")
        
        # Print summary
        self.print_summary()
        
        return len(self.errors) == 0


if __name__ == "__main__":
    initializer = SystemInitializer()
    success = initializer.run()
    sys.exit(0 if success else 1)
