"""Synchronous multi-file video loader with YOLO11 detection."""

from typing import Dict, List, Tuple, Any, Iterator, Optional, Callable
import cv2
import numpy as np
import logging
import time
from ultralytics import YOLO
from pathlib import Path
import torch

from src.utils.config import load_config
from src.core.trackers.ocsort import OCSort, Track

logger = logging.getLogger(__name__)


class MultiFileVisualEngine:
    """
    High-Frequency Visual State Estimation (Fast Path) - Phase 1 of HSGF.
    
    This layer is responsible for real-time state estimation (>30 Hz) on the NVIDIA GTX 1650 Ti.
    Produces Candidate Tracklets (τ_cand) which are tentative and subject to SIS validation.
    
    Components:
    - Detection Model: YOLO11-Nano isolates regions of interest R_t
    - Motion Association: Kalman Filter (via OC-SORT) predicts state vector X_t = [u, v, ȧ, v̇]
    - Output: Candidate Tracklets τ_cand (tentative, subject to SIS validation)
    """
    
    def __init__(self, config_path: str = "config.yaml") -> None:
        """
        Initialize MultiFileVisualEngine.
        
        Args:
            config_path: Path to configuration YAML file.
        """
        # Load configuration
        config = load_config(config_path)
        cameras_config = config.get("cameras", {})
        system_config = config.get("system", {})
        
        # Get resize dimensions (default to 640x360)
        self.resize_w = system_config.get("resize_w", 640)
        self.resize_h = system_config.get("resize_h", 360)
        
        # Get GPU ID and frame skip settings
        self.gpu_id = system_config.get("gpu_id", 0)
        self.skip_frames = system_config.get("skip_frames", 3)
        
        # Check CUDA availability - CRITICAL: Raise error if CUDA unavailable
        # Force CUDA initialization by attempting to get device count first
        # This helps with Windows DLL loading issues
        try:
            device_count = torch.cuda.device_count()
            cuda_available = torch.cuda.is_available()
        except Exception as init_error:
            # CUDA initialization failed
            cuda_available = False
            device_count = 0
            init_error_msg = str(init_error)
        else:
            init_error_msg = None
        
        if not cuda_available:
            # Gather diagnostic information
            error_msg = "\n" + "="*70 + "\n"
            error_msg += "CUDA UNAVAILABLE - Diagnostic Information\n"
            error_msg += "="*70 + "\n"
            error_msg += f"PyTorch Version: {torch.__version__}\n"
            error_msg += f"PyTorch CUDA Built: {torch.version.cuda if hasattr(torch.version, 'cuda') else 'N/A'}\n"
            error_msg += f"CUDA Available: {cuda_available}\n"
            error_msg += f"CUDA Device Count: {device_count}\n"
            if init_error_msg:
                error_msg += f"CUDA Initialization Error: {init_error_msg}\n"
            
            # Check if PyTorch was built with CUDA support
            if not hasattr(torch.version, 'cuda') or torch.version.cuda is None:
                error_msg += "\n⚠️  ISSUE: PyTorch was installed WITHOUT CUDA support (CPU-only version).\n"
                error_msg += "\nSOLUTION:\n"
                error_msg += "1. Uninstall current PyTorch: pip uninstall torch torchvision torchaudio\n"
                error_msg += "2. Install CUDA-enabled PyTorch from: https://pytorch.org/get-started/locally/\n"
                error_msg += "   Example for CUDA 11.8: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118\n"
                error_msg += "   Example for CUDA 12.1: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121\n"
            else:
                error_msg += f"\n⚠️  PyTorch has CUDA support (version {torch.version.cuda}), but CUDA is not available.\n"
                error_msg += "\nPOSSIBLE ISSUES:\n"
                error_msg += "1. NVIDIA GPU drivers not installed or outdated\n"
                error_msg += "2. CUDA runtime DLLs not found (Windows PATH issue)\n"
                error_msg += "3. CUDA toolkit not installed or version mismatch\n"
                error_msg += "4. GPU not detected by system\n"
                if init_error_msg:
                    error_msg += f"5. CUDA initialization failed: {init_error_msg}\n"
                error_msg += "\nSOLUTION:\n"
                error_msg += "1. Verify GPU: nvidia-smi (should show your GPU)\n"
                error_msg += "2. Install/update NVIDIA drivers: https://www.nvidia.com/drivers\n"
                error_msg += "3. Restart your terminal/IDE after installing PyTorch with CUDA\n"
                error_msg += "4. Check if CUDA DLLs are accessible (PyTorch includes them, but Windows may need PATH)\n"
                error_msg += "5. Try: python -c \"import torch; print(torch.cuda.is_available())\" to test\n"
            
            error_msg += "\n" + "="*70 + "\n"
            error_msg += "This system REQUIRES CUDA-capable GPU. Cannot fallback to CPU.\n"
            error_msg += "="*70
            
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        # Verify GPU device exists and test actual GPU operation
        try:
            gpu_name = torch.cuda.get_device_name(self.gpu_id)
            
            # Test actual GPU operation to ensure CUDA is fully functional
            try:
                test_tensor = torch.zeros(10, 10).cuda(device=self.gpu_id)
                _ = test_tensor * 2  # Simple operation
                del test_tensor
                torch.cuda.empty_cache()
            except Exception as gpu_test_error:
                error_msg = f"CUDA device {self.gpu_id} detected but GPU operations failed.\n"
                error_msg += f"Device name: {gpu_name}\n"
                error_msg += f"Error: {gpu_test_error}\n"
                error_msg += "This usually indicates a driver or CUDA runtime issue.\n"
                error_msg += "Try restarting your terminal/IDE or reinstalling PyTorch with CUDA."
                logger.error(error_msg)
                raise RuntimeError(error_msg)
                
        except RuntimeError:
            # Re-raise our custom errors
            raise
        except Exception as e:
            error_msg = f"Failed to access GPU device {self.gpu_id}: {e}\n"
            error_msg += f"Available devices: {torch.cuda.device_count()}\n"
            error_msg += "Check config.yaml 'gpu_id' setting."
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        logger.info(f"[SYSTEM]   CUDA Check: PASSED (Device: {gpu_name})")
        
        logger.info(f"[SYSTEM]   Optimization Mode:")
        logger.info(f"           - Resize: {self.resize_w}x{self.resize_h}")
        logger.info(f"           - Skip Factor: {self.skip_frames} (Inference on frames 0, {self.skip_frames}, {self.skip_frames*2}...)")
        
        # Extract camera configurations
        self.camera_configs: List[Dict[str, Any]] = []
        for cam_id, cam_config in cameras_config.items():
            self.camera_configs.append({
                "id": cam_id,
                "path": cam_config.get("path"),
                "start_offset": cam_config.get("start_offset", 0)
            })
        
        # Initialize YOLO11-Nano model with forced GPU device
        # Detection Model: Lightweight CNN that isolates regions of interest R_t
        device = f"cuda:{self.gpu_id}"
        try:
            self.model = YOLO("yolo11n.pt")
            # Force device after model creation
            self.model.to(device)
        except Exception as e:
            logger.error(f"YOLO model initialization failed: {e}")
            raise
        
        # Initialize OC-SORT trackers for each camera
        # OC-SORT uses Kalman Filter to predict state vector:
        # X_t = [u, v, ȧ, v̇] where:
        #   u, v: position coordinates (center x, center y)
        #   ȧ, v̇: velocity components (velocity x, velocity y)
        # This enables inter-frame association for track formation
        self.trackers: Dict[str, OCSort] = {}
        for cam_config in self.camera_configs:
            self.trackers[cam_config["id"]] = OCSort(
                det_thresh=0.4,
                max_age=30
            )
        
        # Initialize VideoCapture objects
        self.captures: List[cv2.VideoCapture] = []
        self.fps_list: List[float] = []
        
        for cam_config in self.camera_configs:
            video_path = cam_config["path"]
            if not Path(video_path).exists():
                logger.error(f"Video file not found: {video_path}")
                raise FileNotFoundError(f"Video file not found: {video_path}")
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.error(f"Failed to open video: {video_path}")
                raise RuntimeError(f"Failed to open video: {video_path}")
            
            # Get FPS for sync calculation
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                logger.error(f"Invalid FPS for video: {video_path}")
                raise RuntimeError(f"Invalid FPS for video: {video_path}")
            
            self.fps_list.append(fps)
            self.captures.append(cap)
        
        # Frame skipping state: track frame counters and cached detections per camera
        self.frame_counters: Dict[str, int] = {}
        self.cached_detections: Dict[str, Any] = {}
        
        # Initialize frame counters
        for cam_config in self.camera_configs:
            self.frame_counters[cam_config["id"]] = 0
            self.cached_detections[cam_config["id"]] = None
        
        # Sync all cameras to their start offsets
        self._sync_cameras()
        
        # Confusion event handler (set via set_confusion_handler)
        # Handler signature: (cam_id: str, confusion_event: Dict, frames: List[np.ndarray], vector: np.ndarray) -> None
        self.confusion_handler: Optional[Callable] = None
    
    def set_confusion_handler(
        self,
        handler: Callable[[str, Dict[str, Any], List[np.ndarray], np.ndarray], None]
    ) -> None:
        """
        Set confusion event handler for event-triggered Slow Path.
        
        Args:
            handler: Callback function that takes (cam_id, confusion_event, frames, vector)
        """
        self.confusion_handler = handler
    
    def _sync_cameras(self) -> None:
        """Seek all cameras to their respective start_offset frames."""
        for i, (cam_config, cap) in enumerate(zip(self.camera_configs, self.captures)):
            start_offset = cam_config["start_offset"]
            fps = self.fps_list[i]
            target_frame = int(start_offset * fps)
            
            # Seek to target frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
    
    def _count_vehicles(self, results: Any) -> int:
        """
        Count vehicle detections (classes 2, 3, 5, 7: car, motorcycle, bus, truck).
        
        Args:
            results: YOLO Results object.
            
        Returns:
            Number of vehicle detections.
        """
        if results.boxes is None or len(results.boxes) == 0:
            return 0
        
        vehicle_classes = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
        class_ids = results.boxes.cls.cpu().numpy().astype(int)
        vehicle_mask = np.isin(class_ids, vehicle_classes)
        return int(np.sum(vehicle_mask))
    
    def _yolo_to_ocsort_format(self, yolo_results: Any) -> np.ndarray:
        """
        Convert YOLO Results to OC-SORT detection format.
        
        Args:
            yolo_results: YOLO Results object
            
        Returns:
            Detection array (N, 5) with columns [x1, y1, x2, y2, score]
        """
        if yolo_results.boxes is None or len(yolo_results.boxes) == 0:
            return np.empty((0, 5), dtype=np.float32)
        
        # Filter vehicle classes (2, 3, 5, 7: car, motorcycle, bus, truck)
        vehicle_classes = [2, 3, 5, 7]
        class_ids = yolo_results.boxes.cls.cpu().numpy().astype(int)
        vehicle_mask = np.isin(class_ids, vehicle_classes)
        
        if not np.any(vehicle_mask):
            return np.empty((0, 5), dtype=np.float32)
        
        # Extract bboxes and scores
        boxes = yolo_results.boxes.xyxy.cpu().numpy()[vehicle_mask]  # (N, 4) [x1, y1, x2, y2]
        scores = yolo_results.boxes.conf.cpu().numpy()[vehicle_mask]  # (N,)
        
        # Combine into OC-SORT format: (N, 5) [x1, y1, x2, y2, score]
        detections = np.column_stack([boxes, scores]).astype(np.float32)
        
        return detections
    
    def read_frame(self) -> Iterator[Tuple[str, np.ndarray, np.ndarray, Any, List[Track]]]:
        """
        Read frames from all cameras and perform detection with frame skipping.
        
        Yields:
            Tuple of (cam_id, frame_original, frame_resized, detections, tracks) where:
            - cam_id: Camera identifier string
            - frame_original: Original frame (full resolution) as numpy array
            - frame_resized: Resized frame (640x360) as numpy array
            - detections: YOLO Results object
            - tracks: List of Track objects (mutable, for semantic governance)
        """
        while True:
            for i, (cam_config, cap) in enumerate(zip(self.camera_configs, self.captures)):
                cam_id = cam_config["id"]
                frame_counter = self.frame_counters[cam_id]
                
                # Read frame
                ret, frame = cap.read()
                
                # Loop logic: if read fails, reset to frame 0
                if not ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()
                    if not ret:
                        # If still fails, skip this camera for this iteration
                        continue
                    # Reset frame counter on loop
                    self.frame_counters[cam_id] = 0
                    frame_counter = 0
                
                # Resize frame to 640x360 BEFORE any processing
                frame_resized = cv2.resize(frame, (self.resize_w, self.resize_h))
                
                # Frame skipping logic: only run inference every skip_frames frames
                should_run_inference = (frame_counter % self.skip_frames == 0)
                
                if should_run_inference:
                    # Run YOLO detection on current frame
                    inference_start = time.perf_counter()
                    try:
                        results = self.model(frame_resized, verbose=False)
                        inference_time_ms = (time.perf_counter() - inference_start) * 1000
                        
                        # Cache detections only (not frames - always use current frame)
                        self.cached_detections[cam_id] = results[0]
                        
                        # Count vehicle detections
                        vehicle_count = self._count_vehicles(results[0])
                        
                        # OPTIMIZATION: Log only every 30 frames (1 second at 30 FPS) to reduce I/O overhead
                        # Log significant events immediately (first frame, errors)
                        should_log = (frame_counter % 30 == 0) or (frame_counter == 0)
                        
                        if should_log:
                            start_offset = cam_config.get("start_offset", 0)
                            delayed_start_note = " (Delayed Start)" if start_offset > 0 else ""
                            if vehicle_count > 0:
                                logger.info(f"[VISUAL]   {cam_id} | Frame {frame_counter}  | Inference Done ({inference_time_ms:.0f}ms) | Detected: {vehicle_count} Car{'s' if vehicle_count > 1 else ''}{delayed_start_note}")
                            else:
                                logger.warning(f"[VISUAL]   {cam_id} | Frame {frame_counter}  | Inference Done ({inference_time_ms:.0f}ms) | WARNING: No detections found")
                        
                    except Exception as e:
                        logger.error(f"YOLO inference error for {cam_id} frame {frame_counter}: {e}")
                        raise
                else:
                    # Use cached detections from last inference, but keep current frame
                    if self.cached_detections[cam_id] is not None:
                        results = [self.cached_detections[cam_id]]
                        # frame_resized stays as current frame (already set above)
                        # OPTIMIZATION: Skip logging for cached frames (reduce I/O)
                        # logger.info(f"[VISUAL]   {cam_id} | Frame {frame_counter}  | SKIPPED (Cached Detections)")
                    else:
                        # No cached detections yet - run inference anyway on first frame
                        logger.warning(f"[VISUAL]   {cam_id} | Frame {frame_counter}  | No cache, running inference")
                        inference_start = time.perf_counter()
                        try:
                            results = self.model(frame_resized, verbose=False)
                            inference_time_ms = (time.perf_counter() - inference_start) * 1000
                            
                            # Cache detections only
                            self.cached_detections[cam_id] = results[0]
                            
                            # Count vehicle detections
                            vehicle_count = self._count_vehicles(results[0])
                            
                            # OPTIMIZATION: Log only every 30 frames or on first frame
                            should_log = (frame_counter % 30 == 0) or (frame_counter == 0)
                            
                            if should_log:
                                start_offset = cam_config.get("start_offset", 0)
                                delayed_start_note = " (Delayed Start)" if start_offset > 0 else ""
                                if vehicle_count > 0:
                                    logger.info(f"[VISUAL]   {cam_id} | Frame {frame_counter}  | Inference Done ({inference_time_ms:.0f}ms) | Detected: {vehicle_count} Car{'s' if vehicle_count > 1 else ''}{delayed_start_note}")
                                else:
                                    logger.warning(f"[VISUAL]   {cam_id} | Frame {frame_counter}  | Inference Done ({inference_time_ms:.0f}ms) | WARNING: No detections found")
                        except Exception as e:
                            logger.error(f"YOLO inference error for {cam_id} frame {frame_counter}: {e}")
                            raise
                
                # Increment frame counter
                self.frame_counters[cam_id] = frame_counter + 1
                
                # Convert YOLO detections to OC-SORT format
                detections_array = self._yolo_to_ocsort_format(results[0])
                
                # Create confusion callback if handler is set
                confusion_callback = None
                if self.confusion_handler is not None:
                    def create_confusion_callback(cam_id: str, frame_original: np.ndarray):
                        """Create confusion callback for this camera and frame."""
                        def callback(confusion_event: Dict[str, Any]) -> None:
                            """Handle confusion event - trigger Slow Path."""
                            track_id = confusion_event["track_id"]
                            bbox = confusion_event.get("bbox", [])
                            
                            # Extract frame crop for this track
                            if len(bbox) == 4:
                                x1, y1, x2, y2 = map(int, bbox)
                                # Ensure bbox is within frame bounds
                                h, w = frame_original.shape[:2]
                                x1 = max(0, min(x1, w))
                                y1 = max(0, min(y1, h))
                                x2 = max(0, min(x2, w))
                                y2 = max(0, min(y2, h))
                                
                                if x2 > x1 and y2 > y1:
                                    frame_crop = frame_original[y1:y2, x1:x2].copy()
                                    # For now, use single frame (handler will accumulate if needed)
                                    frames = [frame_crop]
                                    
                                    # Generate simple embedding (handler should use proper embedding)
                                    # This is a placeholder - the handler should get the actual embedding
                                    vector = np.zeros(768, dtype=np.float32)  # Placeholder
                                    
                                    # Call handler (it will handle async processing)
                                    self.confusion_handler(cam_id, confusion_event, frames, vector)
                        return callback
                    confusion_callback = create_confusion_callback(cam_id, frame)
                
                # Update tracker and get mutable track objects and confusion events
                tracker = self.trackers[cam_id]
                tracks, confusion_events = tracker.update(detections_array, confusion_callback=confusion_callback)
                
                # Yield (cam_id, frame_original, frame_resized, detections, tracks)
                yield (cam_id, frame, frame_resized, results[0], tracks)
    
    def release(self) -> None:
        """Release all video capture resources."""
        for cap in self.captures:
            if cap.isOpened():
                cap.release()
