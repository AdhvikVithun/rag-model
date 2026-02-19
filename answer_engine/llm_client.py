"""
LLM Client Module
Supports Ollama and vLLM backends for gpt-oss:20b
"""

import json
import logging
import time
from typing import Dict, List, Optional, Generator
from dataclasses import dataclass
import requests

from config.settings import LLMConfig

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    """Response from LLM"""
    content: str
    model: str
    tokens_used: int
    generation_time: float
    finish_reason: str


class LLMClient:
    """
    Client for interacting with LLM backends
    Supports both Ollama and vLLM
    """
    
    def __init__(self, config: Optional[LLMConfig] = None):
        """
        Initialize LLM client
        
        Args:
            config: LLM configuration (uses defaults if not provided)
        """
        self.config = config or LLMConfig()
        
        # Set up endpoints based on API type
        if self.config.api_type == "ollama":
            self.generate_endpoint = f"{self.config.api_base}/api/generate"
            self.chat_endpoint = f"{self.config.api_base}/api/chat"
        elif self.config.api_type == "vllm":
            self.generate_endpoint = f"{self.config.api_base}/v1/completions"
            self.chat_endpoint = f"{self.config.api_base}/v1/chat/completions"
        else:
            raise ValueError(f"Unsupported API type: {self.config.api_type}")
    
    def _check_connection(self) -> bool:
        """Check if LLM server is reachable"""
        try:
            if self.config.api_type == "ollama":
                response = requests.get(f"{self.config.api_base}/api/tags", timeout=5)
            else:
                response = requests.get(f"{self.config.api_base}/v1/models", timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.error(f"LLM server not reachable: {e}")
            return False
    
    def generate(self, 
                 prompt: str,
                 system_prompt: Optional[str] = None,
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None,
                 stop_sequences: Optional[List[str]] = None) -> LLMResponse:
        """
        Generate completion from LLM
        
        Args:
            prompt: User prompt
            system_prompt: Optional system message
            temperature: Override default temperature
            max_tokens: Override default max tokens
            stop_sequences: Optional stop sequences
            
        Returns:
            LLMResponse with generated content
        """
        temperature = temperature if temperature is not None else self.config.temperature
        max_tokens = max_tokens or self.config.max_tokens
        
        start_time = time.time()
        
        if self.config.api_type == "ollama":
            return self._generate_ollama(
                prompt, system_prompt, temperature, max_tokens, stop_sequences
            )
        else:
            return self._generate_vllm(
                prompt, system_prompt, temperature, max_tokens, stop_sequences
            )
    
    def _generate_ollama(self,
                          prompt: str,
                          system_prompt: Optional[str],
                          temperature: float,
                          max_tokens: int,
                          stop_sequences: Optional[List[str]]) -> LLMResponse:
        """Generate using Ollama chat API for gpt-oss:20b (thinking model)"""
        start_time = time.time()
        
        # Build options with all Ollama-specific settings
        options = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": self.config.num_ctx,
            "repeat_penalty": self.config.repeat_penalty,
            "top_k": self.config.top_k,
            "top_p": self.config.top_p,
        }
        
        # Add optional settings
        if self.config.num_gpu != -1:
            options["num_gpu"] = self.config.num_gpu
        if self.config.num_thread > 0:
            options["num_thread"] = self.config.num_thread
        if self.config.use_mmap:
            options["use_mmap"] = self.config.use_mmap
        if self.config.use_mlock:
            options["use_mlock"] = self.config.use_mlock
        
        if stop_sequences:
            options["stop"] = stop_sequences
        
        # Use chat endpoint (more reliable for thinking models like gpt-oss:20b)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "stream": False,
            "options": options,
            "keep_alive": self.config.keep_alive
        }
        
        try:
            logger.info(f"Calling Ollama chat API ({self.config.model_name})...")
            response = requests.post(
                self.chat_endpoint,
                json=payload,
                timeout=self.config.timeout
            )
            response.raise_for_status()
            data = response.json()
            
            # Extract content from chat response
            message = data.get("message", {})
            content = message.get("content", "")
            thinking = message.get("thinking", "")
            
            # Handle thinking models like gpt-oss:20b
            # Sometimes the model puts the final answer in thinking and leaves content empty.
            # Strategy: prefer content; if empty, try to extract answer from thinking;
            # only use hardcoded fallback as last resort.
            if not content.strip():
                if thinking.strip():
                    logger.warning("LLM returned empty content but has thinking. "
                                   "Attempting to extract answer from thinking output...")
                    # Try to extract a "Final Answer" section from thinking
                    import re
                    final_answer_match = re.search(
                        r'(?:##\s*Final\s*Answer|Answer:|ANSWER:)\s*([\s\S]+?)(?=\n##|\Z)',
                        thinking, re.IGNORECASE
                    )
                    if final_answer_match:
                        content = final_answer_match.group(1).strip()
                        logger.info(f"Extracted answer from thinking: {len(content)} chars")
                    else:
                        # Use the last substantial paragraph from thinking as the answer
                        paragraphs = [p.strip() for p in thinking.split('\n\n') if p.strip() and len(p.strip()) > 30]
                        if paragraphs:
                            content = paragraphs[-1]
                            logger.info(f"Used last paragraph from thinking: {len(content)} chars")
                        else:
                            content = "NOT FOUND in provided documents. The model could not generate a grounded answer."
                            logger.warning("No usable content found in thinking output either.")
                else:
                    content = "NOT FOUND in provided documents. The model could not generate a grounded answer."
            
            logger.info(f"LLM response received: {len(content)} chars in {time.time() - start_time:.1f}s")
            
            return LLMResponse(
                content=content,
                model=self.config.model_name,
                tokens_used=data.get("eval_count", 0),
                generation_time=time.time() - start_time,
                finish_reason=data.get("done_reason", "stop")
            )
            
        except requests.exceptions.Timeout:
            logger.error(f"Ollama API timeout after {self.config.timeout}s")
            raise RuntimeError(f"LLM generation timed out after {self.config.timeout}s")
        except requests.exceptions.RequestException as e:
            logger.error(f"Ollama API error: {e}")
            raise RuntimeError(f"LLM generation failed: {e}")
    
    def _generate_vllm(self,
                        prompt: str,
                        system_prompt: Optional[str],
                        temperature: float,
                        max_tokens: int,
                        stop_sequences: Optional[List[str]]) -> LLMResponse:
        """Generate using vLLM OpenAI-compatible API"""
        start_time = time.time()
        
        # Build messages for chat endpoint
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        if stop_sequences:
            payload["stop"] = stop_sequences
        
        try:
            response = requests.post(
                self.chat_endpoint,
                json=payload,
                timeout=self.config.timeout
            )
            response.raise_for_status()
            data = response.json()
            
            choice = data["choices"][0]
            usage = data.get("usage", {})
            
            return LLMResponse(
                content=choice["message"]["content"],
                model=self.config.model_name,
                tokens_used=usage.get("total_tokens", 0),
                generation_time=time.time() - start_time,
                finish_reason=choice.get("finish_reason", "stop")
            )
            
        except requests.exceptions.RequestException as e:
            logger.error(f"vLLM API error: {e}")
            raise RuntimeError(f"LLM generation failed: {e}")
    
    def generate_stream(self,
                        prompt: str,
                        system_prompt: Optional[str] = None,
                        temperature: Optional[float] = None,
                        max_tokens: Optional[int] = None) -> Generator[str, None, None]:
        """
        Generate completion with streaming
        
        Args:
            prompt: User prompt
            system_prompt: Optional system message
            temperature: Override default temperature
            max_tokens: Override default max tokens
            
        Yields:
            Token strings as they are generated
        """
        temperature = temperature if temperature is not None else self.config.temperature
        max_tokens = max_tokens or self.config.max_tokens
        
        if self.config.api_type == "ollama":
            yield from self._stream_ollama(prompt, system_prompt, temperature, max_tokens)
        else:
            yield from self._stream_vllm(prompt, system_prompt, temperature, max_tokens)
    
    def _stream_ollama(self,
                        prompt: str,
                        system_prompt: Optional[str],
                        temperature: float,
                        max_tokens: int) -> Generator[str, None, None]:
        """Stream using Ollama API"""
        payload = {
            "model": self.config.model_name,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            }
        }
        
        if system_prompt:
            payload["system"] = system_prompt
        
        try:
            response = requests.post(
                self.generate_endpoint,
                json=payload,
                stream=True,
                timeout=self.config.timeout
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    if "response" in data:
                        yield data["response"]
                    if data.get("done", False):
                        break
                        
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            raise
    
    def _stream_vllm(self,
                      prompt: str,
                      system_prompt: Optional[str],
                      temperature: float,
                      max_tokens: int) -> Generator[str, None, None]:
        """Stream using vLLM API"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        payload = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        
        try:
            response = requests.post(
                self.chat_endpoint,
                json=payload,
                stream=True,
                timeout=self.config.timeout
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data)
                            delta = chunk["choices"][0].get("delta", {})
                            if "content" in delta:
                                yield delta["content"]
                        except json.JSONDecodeError:
                            continue
                            
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            raise
    
    def health_check(self) -> Dict:
        """
        Check LLM server health
        
        Returns:
            Dict with health status
        """
        try:
            connected = self._check_connection()
            
            if connected:
                # Get model info for Ollama
                model_info = {}
                if self.config.api_type == "ollama":
                    try:
                        info_response = requests.post(
                            f"{self.config.api_base}/api/show",
                            json={"name": self.config.model_name},
                            timeout=10
                        )
                        if info_response.status_code == 200:
                            data = info_response.json()
                            model_info = {
                                "parameters": data.get("details", {}).get("parameter_size", "unknown"),
                                "quantization": data.get("details", {}).get("quantization_level", "unknown"),
                                "family": data.get("details", {}).get("family", "unknown"),
                            }
                    except:
                        pass
                
                # Try a simple generation
                start = time.time()
                response = self.generate("Say 'OK'", max_tokens=10)
                latency = time.time() - start
                
                result = {
                    "status": "healthy",
                    "connected": True,
                    "model": self.config.model_name,
                    "api_type": self.config.api_type,
                    "api_base": self.config.api_base,
                    "latency_ms": int(latency * 1000),
                    "context_window": self.config.num_ctx,
                }
                result.update(model_info)
                return result
            else:
                return {
                    "status": "unhealthy",
                    "connected": False,
                    "model": self.config.model_name,
                    "api_base": self.config.api_base,
                    "error": "Cannot reach LLM server"
                }
                
        except Exception as e:
            return {
                "status": "unhealthy",
                "connected": False,
                "model": self.config.model_name,
                "error": str(e)
            }
    
    def get_model_info(self) -> Dict:
        """Get detailed information about the current model (Ollama only)"""
        if self.config.api_type != "ollama":
            return {"error": "Model info only available for Ollama"}
        
        try:
            response = requests.post(
                f"{self.config.api_base}/api/show",
                json={"name": self.config.model_name},
                timeout=10
            )
            if response.status_code == 200:
                return response.json()
            return {"error": f"HTTP {response.status_code}"}
        except Exception as e:
            return {"error": str(e)}
    
    def load_model(self) -> bool:
        """Pre-load the model into memory (Ollama only)"""
        if self.config.api_type != "ollama":
            return True
        
        logger.info(f"Pre-loading model {self.config.model_name}...")
        try:
            # Send a minimal request to load the model
            response = requests.post(
                self.generate_endpoint,
                json={
                    "model": self.config.model_name,
                    "prompt": "",
                    "keep_alive": self.config.keep_alive
                },
                timeout=120
            )
            return response.status_code == 200
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
