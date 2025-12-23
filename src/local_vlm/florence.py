"""Local Vehicle Attribute Governor using Microsoft Florence-2-large in float16 precision."""

import json
import logging
import warnings
import asyncio
from typing import Dict, Any, List
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM, AutoConfig
from transformers.modeling_utils import PreTrainedModel

logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings("ignore")

# Monkey-patch PreTrainedModel to handle missing _supports_sdpa attribute
# This fixes compatibility with Florence-2 and newer transformers versions
_original_check_and_adjust = PreTrainedModel._check_and_adjust_attn_implementation
_original_sdpa_can_dispatch = PreTrainedModel._sdpa_can_dispatch
_original_get_correct_attn = PreTrainedModel.get_correct_attn_implementation

def _patched_check_and_adjust_attn(self, attn_implementation, is_init_check=False):
    """Patched version that handles missing _supports_sdpa attribute."""
    try:
        return _original_check_and_adjust(self, attn_implementation, is_init_check)
    except AttributeError as e:
        # If _supports_sdpa is missing or read-only, return eager implementation
        if '_supports_sdpa' in str(e) or 'property' in str(e).lower():
            return "eager"
        raise

def _patched_sdpa_can_dispatch(self, is_init_check=False):
    """Patched version that handles missing _supports_sdpa attribute."""
    try:
        return _original_sdpa_can_dispatch(self, is_init_check)
    except AttributeError as e:
        # If _supports_sdpa doesn't exist or is a property without setter, assume not supported
        if '_supports_sdpa' in str(e) or 'property' in str(e).lower():
            return False
        raise

def _patched_get_correct_attn(self, attn_implementation, is_init_check=False):
    """Patched version that handles missing _supports_sdpa attribute."""
    try:
        return _original_get_correct_attn(self, attn_implementation, is_init_check)
    except AttributeError as e:
        if '_supports_sdpa' in str(e) or 'property' in str(e).lower():
            # If _supports_sdpa is missing or read-only, return eager implementation
            return "eager"
        raise

PreTrainedModel._check_and_adjust_attn_implementation = _patched_check_and_adjust_attn
PreTrainedModel._sdpa_can_dispatch = _patched_sdpa_can_dispatch
PreTrainedModel.get_correct_attn_implementation = _patched_get_correct_attn


class LocalVehicleGovernor:
    """
    Local Semantic Attribute Extraction - Phase 2 of HSGF (Asynchronous Semantic Intelligence Subsystem).
    
    The SIS functions as the authoritative judge. This layer replaces cloud dependencies 
    with an optimized local Vision-Language Model (VLM) for privacy and offline capability.
    
    - Event Trigger: Semantic query initiated when tracklet achieves stability (len(τ) > δ_stable)
    - Local VLM: Microsoft Florence-2 (Large-FP16) performs dense attribute captioning
    - Semantic Signature: Extracts S_vec = {Color, Class, Marks} (human interpretable)
    """
    
    def __init__(self) -> None:
        """
        Initialize LocalVehicleGovernor.
        
        Loads microsoft/Florence-2-large model in float16 precision for VRAM efficiency.
        """
        logger.info("[LOCAL]    Initializing Florence-2-large model (FP16)...")
        
        try:
            # Load processor
            self.processor = AutoProcessor.from_pretrained(
                "microsoft/Florence-2-large",
                trust_remote_code=True
            )
            
            # Load config and set attention implementation to eager to avoid _supports_sdpa error
            config = AutoConfig.from_pretrained(
                "microsoft/Florence-2-large",
                trust_remote_code=True
            )
            # Set attention implementation to eager to avoid SDPA compatibility issues
            config._attn_implementation = "eager"
            
            # Load model (the monkey-patch above should handle the _supports_sdpa issue)
            self.model = AutoModelForCausalLM.from_pretrained(
                "microsoft/Florence-2-large",
                config=config,
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
            
            # Move to CUDA if available
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                self.model = self.model.to(self.device)
                logger.info(f"[LOCAL]    Model loaded on {self.device} (FP16)")
            else:
                self.device = torch.device("cpu")
                self.model = self.model.to(self.device)
                logger.warning("[LOCAL]    CUDA not available, using CPU (slower)")
            
            self.model.eval()  # Set to evaluation mode
            
            # Log VRAM usage
            if torch.cuda.is_available():
                vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
                logger.info(f"[LOCAL]    VRAM Used: {vram_mb:.2f} MB")
            
            # Create thread pool executor for async inference (single worker for GPU)
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="florence-inference")
            
            self.available = True
            
        except Exception as e:
            logger.error(f"[LOCAL]    Failed to load Florence-2 model: {e}")
            self.available = False
            self.model = None
            self.processor = None
            self.executor = None
            raise
    
    def analyze_crop(self, frame_crop: np.ndarray) -> Dict[str, Any]:
        """
        Analyze a single frame crop and extract vehicle attributes.
        
        Args:
            frame_crop: Single frame crop as numpy array (BGR format from OpenCV).
            
        Returns:
            Dictionary with keys: color, class, distinctive_marks
            Format: {"color": str, "class": str, "distinctive_marks": list}
            Note: Matches methodology semantic signature S_vec = {Color, Class, Marks}
        """
        if not self.available:
            return {"color": "", "type": "", "distinctive_marks": []}
        
        # Convert CV2 BGR -> PIL RGB
        if len(frame_crop.shape) == 2:
            # Grayscale, convert to RGB
            frame_rgb = cv2.cvtColor(frame_crop, cv2.COLOR_GRAY2RGB)
        elif frame_crop.shape[2] == 4:
            # BGRA, convert to RGB
            frame_rgb = cv2.cvtColor(frame_crop, cv2.COLOR_BGRA2RGB)
        else:
            # BGR, convert to RGB
            frame_rgb = cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB)
        
        pil_image = Image.fromarray(frame_rgb)
        
        # Task prompt for detailed caption
        task_prompt = "<MORE_DETAILED_CAPTION>"
        
        # Process image and generate caption
        try:
            inputs = self.processor(text=task_prompt, images=pil_image, return_tensors="pt")
            
            # Move inputs to device
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in inputs.items()}
            
            # Generate caption
            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids=inputs["input_ids"],
                    pixel_values=inputs["pixel_values"],
                    max_new_tokens=100,
                    num_beams=3
                )
            
            # Decode the generated text
            generated_text = self.processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]
            
            # Extract structured attributes from raw text using heuristics
            color = self._extract_color(generated_text)
            vehicle_type = self._extract_type(generated_text)
            distinctive_marks = self._extract_distinctive_marks(generated_text)
            
            result = {
                "color": color,
                "class": vehicle_type,  # Methodology uses "Class" in S_vec = {Color, Class, Marks}
                "distinctive_marks": distinctive_marks
            }
            
            logger.debug(f"[FLORENCE] Raw caption: {generated_text}")
            logger.debug(f"[FLORENCE] Extracted: {json.dumps(result, indent=2)}")
            
            return result
            
        except Exception as e:
            logger.error(f"[FLORENCE] Error during analysis: {e}")
            return {"color": "", "type": "", "distinctive_marks": []}
    
    async def analyze_clip(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Analyze vehicle clip and extract attributes.
        
        For compatibility with orchestrator, this method analyzes the middle frame
        of the clip (or first frame if only one frame).
        
        Args:
            frames: List of video frames (numpy arrays) to analyze.
            
        Returns:
            Dictionary with keys: color, class, distinctive_marks
            Format: {"color": str, "class": str, "distinctive_marks": list}
            Note: Matches methodology semantic signature S_vec = {Color, Class, Marks}
        """
        if not self.available:
            return {"color": "", "type": "", "distinctive_marks": []}
        
        if not frames:
            raise ValueError("Frames list cannot be empty")
        
        # Use middle frame for analysis (or first frame if only one)
        frame_idx = len(frames) // 2 if len(frames) > 1 else 0
        frame_crop = frames[frame_idx]
        
        logger.info(f"[LOCAL]    Analyzing frame {frame_idx + 1}/{len(frames)} from clip...")
        
        # Run blocking inference in executor (truly async - doesn't block event loop)
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.executor, self.analyze_crop, frame_crop)
    
    def _extract_color(self, text: str) -> str:
        """
        Extract vehicle color from Florence-2 caption text using simple list matching.
        
        Args:
            text: Raw caption text from Florence-2 (e.g., 'A shiny red truck parked...')
            
        Returns:
            Color string (e.g., 'red', 'blue', 'silver') or 'unknown' if not found.
        """
        text_lower = text.lower()
        
        # Common vehicle colors
        colors = [
            'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink',
            'silver', 'gray', 'grey', 'white', 'black', 'brown', 'beige',
            'tan', 'gold', 'bronze', 'maroon', 'navy', 'teal', 'cyan'
        ]
        
        # Find first matching color
        for color in colors:
            if color in text_lower:
                return color
        
        return 'unknown'
    
    def _extract_type(self, text: str) -> str:
        """
        Extract vehicle type from Florence-2 caption text using simple list matching.
        
        Args:
            text: Raw caption text from Florence-2 (e.g., 'A silver sedan...')
            
        Returns:
            Vehicle type string (e.g., 'car', 'truck', 'van') or 'unknown' if not found.
        """
        text_lower = text.lower()
        
        # Common vehicle types
        vehicle_types = [
            'car', 'sedan', 'coupe', 'hatchback', 'wagon',
            'truck', 'pickup', 'pick-up',
            'van', 'minivan',
            'suv', 'jeep',
            'motorcycle', 'bike', 'bicycle',
            'bus', 'coach',
            'taxi', 'cab'
        ]
        
        # Find first matching type
        for vtype in vehicle_types:
            if vtype in text_lower:
                # Normalize some variations
                if vtype in ['sedan', 'coupe', 'hatchback', 'wagon']:
                    return 'car'
                elif vtype in ['pickup', 'pick-up']:
                    return 'truck'
                elif vtype in ['bike', 'bicycle']:
                    return 'motorcycle'
                elif vtype in ['cab']:
                    return 'taxi'
                else:
                    return vtype
        
        return 'unknown'
    
    def _extract_distinctive_marks(self, text: str) -> List[str]:
        """
        Extract distinctive marks/features from Florence-2 caption text.
        
        Args:
            text: Raw caption text from Florence-2.
            
        Returns:
            List of distinctive features (empty list if none found).
        """
        text_lower = text.lower()
        marks = []
        
        # Common distinctive features
        features = [
            'dented', 'scratch', 'damage', 'broken',
            'roof rack', 'rack',
            'sticker', 'decals', 'logo',
            'spoiler', 'wing',
            'tinted windows', 'tinted',
            'custom', 'modified',
            'rust', 'rusty',
            'bumper', 'fender'
        ]
        
        for feature in features:
            if feature in text_lower:
                marks.append(feature)
        
        return marks

