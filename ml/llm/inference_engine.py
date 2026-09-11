"""
LLM Inference Engine
"""
import threading
import time
from typing import List, Optional
from dataclasses import dataclass
from enum import Enum

try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    LLAMA_CPP_AVAILABLE = False
    print("Warning :llama-cpp-python not installed")

class BackendType(Enum):
    LLAMA_CPP = "llama_cpp"

@dataclass
class LLMConfig:
    """Configuration for LLM inference"""
    model_path:str
    backend: BackendType = BackendType.LLAMA_CPP
    max_token : int = 512
    temprature: float = 0.7
    top_p : float = 0.9
    context_length : int = 2048
    n_thread : int = 4
    n_gpu_layer : int = 0

@dataclass
class InferenceResult:
    text : str
    tokens_generated: int
    time_ms : int
    token_per_second : float
    error : Optional[str] = None
    # Time spent waiting for the model lock before inference could start. Non-zero
    # means requests are queueing behind each other inside this ML service.
    wait_ms : int = 0

class LLMInferenceEngine:
    """
    LLM Inference Engine
    """
    def __init__(self,config: LLMConfig):
        self.config = config
        self.model = None

        # A Llama instance owns a single llama.cpp context and KV-cache. Concurrent
        # calls into it corrupt that state, and the gRPC server hands us requests
        # from a thread pool, so every entry into self.model must hold this lock.
        self._model_lock = threading.Lock()

        if not LLAMA_CPP_AVAILABLE:
            raise ImportError("llama-cpp-python not installed. Run: pip install llama-cpp-python")

        self._load_model()
    
    def _load_model(self):
        print(f"Loading model with llama.cpp : {self.config.model_path}")

        self.model = Llama(
            model_path = self.config.model_path,
            n_ctx = self.config.context_length,
            n_threads = self.config.n_thread,
            n_gpu_layers = self.config.n_gpu_layer,
            verbose = False
        )
        print(f"Model loaded succussfully (threads={self.config.n_thread},gpu_layres={self.config.n_gpu_layer})")

    def generate(self,prompt: str,max_tokens: Optional[int]=None, temperature: Optional[float]=None,top_p: Optional[float]=None) ->InferenceResult:
        lock_start = time.time()
        max_tokens = max_tokens or self.config.max_token
        temperature = temperature or self.config.temprature
        top_p = top_p or self.config.top_p

        with self._model_lock:
            wait_ms = int((time.time()-lock_start)*1000)
            start_time = time.time()
            try:
                output = self.model(
                    prompt,
                    max_tokens = max_tokens,
                    temperature = temperature,
                    top_p =top_p,
                    echo=False
                )
                generate_text = output['choices'][0]['text']
                elapsed_time = int((time.time()-start_time)*1000)

                tokens_generated = len(generate_text.split())
                tokens_per_second = (tokens_generated/elapsed_time)*1000 if elapsed_time>0 else 0

                return InferenceResult(
                    text=generate_text,
                    tokens_generated=tokens_generated,
                    time_ms=elapsed_time,
                    token_per_second=tokens_per_second,
                    error=None,
                    wait_ms=wait_ms,
                )
            except Exception as e:
                elapsed_time = int((time.time()-start_time)*1000)
                return InferenceResult(
                    text="",
                    tokens_generated=0,
                    time_ms=elapsed_time,
                    token_per_second=0,
                    error=str(e),
                    wait_ms=wait_ms,
                )
    def generate_batch(self,prompts: List[str],max_tokens: Optional[int]=None , temperature: Optional[int]=None , top_p : Optional[int]=None)->List[InferenceResult]:
        results=[]
        for i,prompt in enumerate(prompts):
            print(f"Processing prompt {i+1}/{len(prompts)}")
            result = self.generate(prompt,max_tokens,temperature,top_p)
            results.append(result)
        return results