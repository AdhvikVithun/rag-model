"""
Ollama Setup and Integration Script for gpt-oss:20b
Run this script to install, configure, and test Ollama with the RAG system
"""

import subprocess
import sys
import time
import json
import requests
from typing import Dict, Optional, Tuple
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class OllamaSetup:
    """Setup and manage Ollama for Land Due Diligence RAG"""
    
    def __init__(self, host: str = "localhost", port: int = 11434):
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self.model_name = "gpt-oss:20b"
    
    def check_ollama_installed(self) -> bool:
        """Check if Ollama is installed"""
        try:
            result = subprocess.run(
                ["ollama", "--version"],
                capture_output=True,
                text=True
            )
            if result.returncode == 0:
                logger.info(f"✓ Ollama installed: {result.stdout.strip()}")
                return True
        except FileNotFoundError:
            pass
        
        logger.warning("✗ Ollama not found")
        return False
    
    def check_ollama_running(self) -> bool:
        """Check if Ollama server is running"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                logger.info(f"✓ Ollama server running at {self.base_url}")
                return True
        except requests.exceptions.ConnectionError:
            pass
        except Exception as e:
            logger.debug(f"Connection error: {e}")
        
        logger.warning(f"✗ Ollama server not responding at {self.base_url}")
        return False
    
    def start_ollama_server(self) -> bool:
        """Start Ollama server"""
        logger.info("Starting Ollama server...")
        try:
            # Start ollama serve in background
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            
            # Wait for server to start
            for _ in range(30):
                time.sleep(1)
                if self.check_ollama_running():
                    return True
            
            logger.error("Timeout waiting for Ollama server")
            return False
            
        except Exception as e:
            logger.error(f"Failed to start Ollama: {e}")
            return False
    
    def list_models(self) -> Dict:
        """List installed Ollama models"""
        try:
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            logger.error(f"Failed to list models: {e}")
        return {"models": []}
    
    def is_model_installed(self, model_name: Optional[str] = None) -> bool:
        """Check if a specific model is installed"""
        model_name = model_name or self.model_name
        models = self.list_models()
        
        for model in models.get("models", []):
            if model.get("name", "").startswith(model_name.split(":")[0]):
                logger.info(f"✓ Model found: {model.get('name')}")
                return True
        
        logger.warning(f"✗ Model not found: {model_name}")
        return False
    
    def pull_model(self, model_name: Optional[str] = None) -> bool:
        """Pull/download a model"""
        model_name = model_name or self.model_name
        logger.info(f"Pulling model: {model_name}")
        logger.info("This may take a while for large models...")
        
        try:
            # Use streaming to show progress
            response = requests.post(
                f"{self.base_url}/api/pull",
                json={"name": model_name, "stream": True},
                stream=True,
                timeout=None  # No timeout for large downloads
            )
            
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    status = data.get("status", "")
                    
                    if "pulling" in status:
                        completed = data.get("completed", 0)
                        total = data.get("total", 0)
                        if total > 0:
                            pct = (completed / total) * 100
                            print(f"\r  {status}: {pct:.1f}%", end="", flush=True)
                    elif "success" in status.lower():
                        print()
                        logger.info(f"✓ Model pulled successfully: {model_name}")
                        return True
                    else:
                        print(f"\r  {status}", end="", flush=True)
            
            print()
            return self.is_model_installed(model_name)
            
        except Exception as e:
            logger.error(f"Failed to pull model: {e}")
            return False
    
    def test_model(self, model_name: Optional[str] = None) -> Tuple[bool, str]:
        """Test model with a simple prompt"""
        model_name = model_name or self.model_name
        logger.info(f"Testing model: {model_name}")
        
        try:
            start_time = time.time()
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": model_name,
                    "prompt": "Say 'Hello, I am ready for land document analysis.' in one sentence.",
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": 50
                    }
                },
                timeout=120
            )
            
            elapsed = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                result = data.get("response", "")
                tokens = data.get("eval_count", 0)
                
                logger.info(f"✓ Model response ({elapsed:.1f}s, {tokens} tokens):")
                logger.info(f"  \"{result.strip()[:100]}\"")
                return True, result
            else:
                logger.error(f"✗ Model test failed: {response.status_code}")
                return False, ""
                
        except Exception as e:
            logger.error(f"✗ Model test error: {e}")
            return False, ""
    
    def get_model_info(self, model_name: Optional[str] = None) -> Dict:
        """Get detailed model information"""
        model_name = model_name or self.model_name
        
        try:
            response = requests.post(
                f"{self.base_url}/api/show",
                json={"name": model_name}
            )
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            logger.debug(f"Failed to get model info: {e}")
        
        return {}
    
    def configure_for_due_diligence(self) -> Dict:
        """Get recommended Ollama configuration for land due diligence"""
        return {
            "model": self.model_name,
            "api_base": self.base_url,
            "recommended_settings": {
                "temperature": 0.0,  # Deterministic for legal analysis
                "num_ctx": 8192,  # Context window
                "num_predict": 2048,  # Max output tokens
                "repeat_penalty": 1.1,  # Reduce repetition
                "top_k": 40,
                "top_p": 0.9,
                "keep_alive": "30m"  # Keep loaded for 30 minutes
            },
            "system_requirements": {
                "ram_recommended": "32GB+",
                "vram_recommended": "24GB+ for full GPU",
                "storage": "~40GB for model"
            }
        }
    
    def run_full_setup(self) -> bool:
        """Run complete Ollama setup"""
        
        print("=" * 60)
        print("OLLAMA SETUP FOR LAND DUE DILIGENCE RAG")
        print(f"Model: {self.model_name}")
        print("=" * 60)
        print()
        
        # Step 1: Check installation
        print("Step 1: Checking Ollama installation...")
        if not self.check_ollama_installed():
            print()
            print("Please install Ollama first:")
            print("  Windows: Download from https://ollama.ai")
            print("  Linux: curl -fsSL https://ollama.ai/install.sh | sh")
            print("  macOS: brew install ollama")
            return False
        print()
        
        # Step 2: Check/start server
        print("Step 2: Checking Ollama server...")
        if not self.check_ollama_running():
            print("  Attempting to start server...")
            if not self.start_ollama_server():
                print("  Please start Ollama manually: ollama serve")
                return False
        print()
        
        # Step 3: Check/pull model
        print(f"Step 3: Checking model {self.model_name}...")
        if not self.is_model_installed():
            print(f"  Model not found. Pulling {self.model_name}...")
            print("  This will download ~40GB. Continue? (y/n): ", end="")
            
            response = input().strip().lower()
            if response != 'y':
                print("  Skipping model download.")
                print(f"  To download later: ollama pull {self.model_name}")
                return False
            
            if not self.pull_model():
                return False
        print()
        
        # Step 4: Test model
        print("Step 4: Testing model...")
        success, _ = self.test_model()
        if not success:
            print("  Model test failed. Please check Ollama logs.")
            return False
        print()
        
        # Step 5: Show configuration
        print("Step 5: Configuration for RAG system")
        print("-" * 40)
        config = self.configure_for_due_diligence()
        print(f"  Model: {config['model']}")
        print(f"  API Base: {config['api_base']}")
        print()
        print("  Recommended settings (in config/settings.py):")
        for key, value in config['recommended_settings'].items():
            print(f"    {key}: {value}")
        print()
        
        print("=" * 60)
        print("✓ SETUP COMPLETE!")
        print()
        print("Run the RAG system with:")
        print("  python app.py health     # Check system status")
        print("  python app.py ingest ... # Ingest documents")
        print("  python app.py ask '...'  # Ask questions")
        print("=" * 60)
        
        return True


def test_with_rag_system():
    """Test Ollama integration with the RAG system"""
    print("\nTesting Ollama integration with RAG system...")
    
    try:
        from config.settings import LLMConfig
        from answer_engine.llm_client import LLMClient
        
        # Create client with default config (Ollama + gpt-oss:20b)
        config = LLMConfig()
        print(f"  Model: {config.model_name}")
        print(f"  API Base: {config.api_base}")
        
        client = LLMClient(config)
        
        # Health check
        health = client.health_check()
        print(f"  Health: {health['status']}")
        
        if health['status'] == 'healthy':
            # Test a simple legal query
            print("\n  Testing legal document analysis prompt...")
            response = client.generate(
                prompt="Summarize what information should be in an Encumbrance Certificate.",
                system_prompt="You are a land document analysis assistant. Be brief.",
                max_tokens=100
            )
            print(f"  Response ({response.generation_time:.1f}s):")
            print(f"  {response.content[:200]}...")
            print("\n✓ RAG system integration successful!")
            return True
        else:
            print(f"  Error: {health.get('error', 'Unknown')}")
            return False
            
    except ImportError as e:
        print(f"  Import error: {e}")
        print("  Make sure you're running from the project root.")
        return False
    except Exception as e:
        print(f"  Error: {e}")
        return False


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Ollama Setup for Land Due Diligence RAG"
    )
    parser.add_argument(
        "--host", 
        default="localhost",
        help="Ollama host (default: localhost)"
    )
    parser.add_argument(
        "--port", 
        type=int, 
        default=11434,
        help="Ollama port (default: 11434)"
    )
    parser.add_argument(
        "--model",
        default="gpt-oss:20b",
        help="Model to use (default: gpt-oss:20b)"
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Only test existing setup"
    )
    parser.add_argument(
        "--test-rag",
        action="store_true",
        help="Test integration with RAG system"
    )
    
    args = parser.parse_args()
    
    setup = OllamaSetup(host=args.host, port=args.port)
    setup.model_name = args.model
    
    if args.test_rag:
        sys.exit(0 if test_with_rag_system() else 1)
    
    if args.test_only:
        # Quick test
        if setup.check_ollama_running():
            success, _ = setup.test_model()
            sys.exit(0 if success else 1)
        else:
            print("Ollama server not running")
            sys.exit(1)
    
    # Full setup
    success = setup.run_full_setup()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
