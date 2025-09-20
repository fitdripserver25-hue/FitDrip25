import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Optional, Any, Union
import logging
import threading
import time
from contextlib import contextmanager
import gc
import psutil
import os

logger = logging.getLogger(__name__)

class ModelCache:
    """Thread-safe model caching system for efficient model management"""
    
    def __init__(self, max_memory_gb: float = 4.0, cache_timeout: int = 3600):
        """
        Initialize model cache
        
        Args:
            max_memory_gb: Maximum memory usage in GB for cached models
            cache_timeout: Time in seconds before unused models are evicted
        """
        self.max_memory_bytes = max_memory_gb * 1024 * 1024 * 1024
        self.cache_timeout = cache_timeout
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.lock = threading.RLock()
        self.access_times: Dict[str, float] = {}
        
        logger.info(f"Initialized model cache with {max_memory_gb}GB limit")
    
    def get_memory_usage(self) -> int:
        """Get current memory usage of cached models in bytes"""
        total_memory = 0
        for model_info in self.cache.values():
            if 'memory_size' in model_info:
                total_memory += model_info['memory_size']
        return total_memory
    
    def estimate_model_memory(self, model: nn.Module) -> int:
        """Estimate memory usage of a model in bytes"""
        param_size = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
        return param_size + buffer_size
    
    def evict_oldest(self) -> None:
        """Evict the oldest accessed model from cache"""
        if not self.access_times:
            return
        
        oldest_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
        self.remove(oldest_key)
        logger.info(f"Evicted model '{oldest_key}' from cache")
    
    def evict_expired(self) -> None:
        """Evict models that have exceeded the cache timeout"""
        current_time = time.time()
        expired_keys = [
            key for key, access_time in self.access_times.items()
            if current_time - access_time > self.cache_timeout
        ]
        
        for key in expired_keys:
            self.remove(key)
            logger.info(f"Evicted expired model '{key}' from cache")
    
    def put(self, key: str, model: nn.Module, metadata: Optional[Dict] = None) -> bool:
        """Add model to cache"""
        with self.lock:
            # Estimate memory usage
            model_memory = self.estimate_model_memory(model)
            
            # Check if we need to evict models to make space
            while (self.get_memory_usage() + model_memory > self.max_memory_bytes and 
                   len(self.cache) > 0):
                self.evict_oldest()
            
            # Check if model still fits after eviction
            if model_memory > self.max_memory_bytes:
                logger.warning(f"Model '{key}' too large for cache ({model_memory / 1024**3:.2f}GB)")
                return False
            
            # Add to cache
            self.cache[key] = {
                'model': model,
                'memory_size': model_memory,
                'metadata': metadata or {}
            }
            self.access_times[key] = time.time()
            
            logger.info(f"Cached model '{key}' ({model_memory / 1024**2:.1f}MB)")
            return True
    
    def get(self, key: str) -> Optional[nn.Module]:
        """Get model from cache"""
        with self.lock:
            if key in self.cache:
                self.access_times[key] = time.time()
                return self.cache[key]['model']
            return None
    
    def remove(self, key: str) -> bool:
        """Remove model from cache"""
        with self.lock:
            if key in self.cache:
                del self.cache[key]
                if key in self.access_times:
                    del self.access_times[key]
                # Force garbage collection
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                return True
            return False
    
    def clear(self) -> None:
        """Clear all cached models"""
        with self.lock:
            self.cache.clear()
            self.access_times.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("Cleared model cache")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        with self.lock:
            total_memory = self.get_memory_usage()
            return {
                'cached_models': len(self.cache),
                'total_memory_mb': total_memory / 1024**2,
                'memory_usage_percent': (total_memory / self.max_memory_bytes) * 100,
                'models': list(self.cache.keys())
            }


class ModelManager:
    """Centralized model loading and management system"""
    
    def __init__(self, 
                 checkpoint_dir: Union[str, Path] = "checkpoints",
                 device: str = "auto",
                 cache_config: Optional[Dict] = None):
        """
        Initialize model manager
        
        Args:
            checkpoint_dir: Directory containing model checkpoints
            device: Device to load models on ('auto', 'cpu', 'cuda')
            cache_config: Configuration for model cache
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = self._determine_device(device)
        
        # Initialize cache
        cache_config = cache_config or {}
        self.cache = ModelCache(
            max_memory_gb=cache_config.get('max_memory_gb', 4.0),
            cache_timeout=cache_config.get('cache_timeout', 3600)
        )
        
        # Model registry (empty; use register_model to populate)
        self.model_registry: Dict[str, Dict[str, Any]] = {}
        
        logger.info(f"Initialized ModelManager on device: {self.device}")
    
    def _determine_device(self, device: str) -> torch.device:
        """Determine the best device to use"""
        if device == "auto":
            if torch.cuda.is_available():
                # Check CUDA memory
                try:
                    gpu_memory = torch.cuda.get_device_properties(0).total_memory
                    if gpu_memory > 4 * 1024**3:  # 4GB minimum
                        return torch.device("cuda")
                except:
                    pass
            return torch.device("cpu")
        else:
            return torch.device(device)
    
    def register_model_class(self, model_name: str, model_class: type) -> None:
        """Register a model class for loading"""
        if model_name in self.model_registry:
            self.model_registry[model_name]['class'] = model_class
            logger.info(f"Registered model class for '{model_name}'")
        else:
            logger.warning(f"Unknown model name '{model_name}' for registration")
    
    def register_model(self, model_name: str, config: Dict[str, Any]) -> None:
        """Register a model with full configuration as used by the pipeline"""
        try:
            model_class = config.get('model_class')
            if model_class is None:
                logger.error(f"register_model missing 'model_class' for '{model_name}'")
                return
            model_args = config.get('model_args', {}) or {}
            checkpoint_path = config.get('checkpoint_path')
            checkpoint_paths = config.get('checkpoint_paths')
            device = config.get('device', self.device)
            
            self.model_registry[model_name] = {
                'class': model_class,
                'model_args': model_args,
                'checkpoint_path': Path(checkpoint_path) if checkpoint_path else None,
                'checkpoint_paths': {k: Path(v) for k, v in checkpoint_paths.items()} if isinstance(checkpoint_paths, dict) else None,
                'device': device,
            }
            cp_desc = list(checkpoint_paths.keys()) if isinstance(checkpoint_paths, dict) else (['checkpoint_path'] if checkpoint_path else [])
            logger.info(f"Registered model '{model_name}' (args={list(model_args.keys())}, checkpoints={cp_desc})")
        except Exception as e:
            logger.error(f"Failed to register model '{model_name}': {e}")
    
    def load_model(self, model_name: str, force_reload: bool = False) -> Optional[nn.Module]:
        """
        Load a model with caching
        
        Args:
            model_name: Name of the model to load
            force_reload: Force reload even if cached
            
        Returns:
            Loaded model or None if failed
        """
        # Check cache first
        if not force_reload:
            cached_model = self.cache.get(model_name)
            if cached_model is not None:
                logger.info(f"Retrieved '{model_name}' from cache")
                return cached_model
        
        # Load model
        model = self._load_model_from_disk(model_name)
        if model is not None:
            # Cache the model
            self.cache.put(model_name, model, {'loaded_at': time.time()})
        
        return model
    
    def _load_model_from_disk(self, model_name: str) -> Optional[nn.Module]:
        """Load model from disk"""
        if model_name not in self.model_registry:
            logger.error(f"Unknown model: {model_name}")
            return None
        
        model_info = self.model_registry[model_name]
        model_class = model_info['class']
        model_args = model_info.get('model_args', {}) or {}
        checkpoint_path = model_info.get('checkpoint_path')
        checkpoint_paths = model_info.get('checkpoint_paths')
        device = model_info.get('device', self.device)
        
        if model_class is None:
            logger.error(f"Model class not registered for '{model_name}'")
            return None
        
        try:
            # Initialize model (support class or factory function with args)
            model = model_class(**model_args) if len(model_args) > 0 else model_class()
            model.to(device)
            
            # Load checkpoint(s) if available
            if checkpoint_paths and isinstance(checkpoint_paths, dict):
                for submodule_name, path in checkpoint_paths.items():
                    try:
                        if path and Path(path).exists():
                            logger.info(f"Loading '{model_name}.{submodule_name}' weights from {path}")
                            state = torch.load(path, map_location=device)
                            if isinstance(state, dict):
                                sd = state.get('model_state_dict') or state.get('state_dict') or state
                            else:
                                sd = state
                            submodule = getattr(model, submodule_name, None)
                            if isinstance(submodule, nn.Module):
                                submodule.load_state_dict(sd)
                            else:
                                logger.warning(f"Submodule '{submodule_name}' not found on '{model_name}' for checkpoint loading")
                        else:
                            logger.warning(f"Checkpoint for '{model_name}.{submodule_name}' not found at {path}")
                    except Exception as e:
                        logger.error(f"Failed to load checkpoint for '{model_name}.{submodule_name}': {e}")
            elif checkpoint_path:
                try:
                    if Path(checkpoint_path).exists():
                        logger.info(f"Loading checkpoint for '{model_name}' from {checkpoint_path}")
                        checkpoint = torch.load(checkpoint_path, map_location=device)
                        if isinstance(checkpoint, dict):
                            if 'model_state_dict' in checkpoint:
                                model.load_state_dict(checkpoint['model_state_dict'])
                            elif 'state_dict' in checkpoint:
                                model.load_state_dict(checkpoint['state_dict'])
                            else:
                                model.load_state_dict(checkpoint)
                        else:
                            model.load_state_dict(checkpoint)
                    else:
                        logger.warning(f"No checkpoint found for '{model_name}' at {checkpoint_path}")
                except Exception as e:
                    logger.error(f"Failed to load checkpoint for '{model_name}': {e}")
            else:
                logger.warning(f"No checkpoint provided for '{model_name}', using random initialization")
            
            model.eval()  # Set to evaluation mode
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model '{model_name}': {e}")
            return None
    
    def load_all_models(self) -> Dict[str, Optional[nn.Module]]:
        """Load all registered models"""
        models = {}
        for model_name in self.model_registry.keys():
            models[model_name] = self.load_model(model_name)
        return models
    
    def unload_model(self, model_name: str) -> bool:
        """Unload a model from cache"""
        return self.cache.remove(model_name)
    
    def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get information about a model"""
        if model_name not in self.model_registry:
            return None
        
        info = self.model_registry[model_name].copy()
        info['cached'] = self.cache.get(model_name) is not None
        
        # Check checkpoint existence (single or multiple)
        cp_exists: Union[bool, Dict[str, bool]] = False
        if info.get('checkpoint_paths') and isinstance(info['checkpoint_paths'], dict):
            cp_exists = {k: Path(v).exists() for k, v in info['checkpoint_paths'].items() if v}
        elif info.get('checkpoint_path'):
            cp_exists = Path(info['checkpoint_path']).exists()
        info['checkpoint_exists'] = cp_exists
        
        return info
    
    def get_cache_info(self) -> Dict[str, Any]:
        """Get cache status and configuration"""
        stats = self.cache.get_stats()
        return {
            'device': str(self.device),
            'max_memory_gb': self.cache.max_memory_bytes / 1024**3,
            'cache': stats,
        }
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get system and cache information"""
        # Get system memory info
        memory = psutil.virtual_memory()
        
        info = {
            'device': str(self.device),
            'system_memory_gb': memory.total / 1024**3,
            'available_memory_gb': memory.available / 1024**3,
            'cache_stats': self.cache.get_stats()
        }
        
        # Add GPU info if available
        if torch.cuda.is_available():
            info['gpu_memory_gb'] = torch.cuda.get_device_properties(0).total_memory / 1024**3
            info['gpu_memory_allocated_gb'] = torch.cuda.memory_allocated() / 1024**3
        
        return info
    
    def get_memory_usage(self) -> Dict[str, Any]:
        """Return memory usage details for tests (dict structure)"""
        proc = psutil.Process(os.getpid())
        rss_mb = proc.memory_info().rss / 1024**2
        cache_stats = self.cache.get_stats()
        sys_mem = psutil.virtual_memory()
        usage = {
            'device': str(self.device),
            'process_rss_mb': rss_mb,
            'cache_memory_mb': cache_stats.get('total_memory_mb', 0.0),
            'system_total_gb': sys_mem.total / 1024**3,
            'system_available_gb': sys_mem.available / 1024**3,
        }
        if torch.cuda.is_available():
            try:
                usage['gpu_total_gb'] = torch.cuda.get_device_properties(0).total_memory / 1024**3
                usage['gpu_allocated_gb'] = torch.cuda.memory_allocated() / 1024**3
            except Exception:
                pass
        return usage
    
    @contextmanager
    def temporary_model(self, model_name: str):
        """Context manager for temporary model loading"""
        model = self.load_model(model_name)
        try:
            yield model
        finally:
            # Model remains in cache for potential reuse
            pass
    
    def cleanup(self) -> None:
        """Clean up resources"""
        self.cache.clear()
        logger.info("ModelManager cleanup completed")


# Global model manager instance
_model_manager: Optional[ModelManager] = None

def get_model_manager(**kwargs) -> ModelManager:
    """Get or create global model manager instance"""
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager(**kwargs)
    return _model_manager

def cleanup_model_manager() -> None:
    """Cleanup global model manager"""
    global _model_manager
    if _model_manager is not None:
        _model_manager.cleanup()
        _model_manager = None