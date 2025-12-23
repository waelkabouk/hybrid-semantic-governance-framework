"""Main entry point for Hybrid Vehicle Tracker with Semantic Veto Logic."""

import asyncio
import cv2
import numpy as np
import logging
import os
import time
import torch
from typing import Dict, List, Optional, Tuple, Any, Set
from collections import deque
from dotenv import load_dotenv
from supervision import Detections
from ultralytics.engine.results import Results
import weakref

# Try to import BoundingBoxAnnotator (new API), fallback to BoxAnnotator if not available
try:
    from supervision import BoundingBoxAnnotator as BoxAnnotator
except ImportError:
    from supervision import BoxAnnotator

# Try to import LabelAnnotator for drawing text labels
try:
    from supervision import LabelAnnotator
except ImportError:
    LabelAnnotator = None

# Try to import ColorLookup and Color for annotator configuration
try:
    from supervision import ColorLookup, Color
except ImportError:
    ColorLookup = None
    Color = None

from src.utils.config import load_config
from src.core.visual import MultiFileVisualEngine
from src.orchestration.manager import AsyncOrchestrator, VetoResult, Tracklet
from src.core.trackers.ocsort import Track
from src.core.trackers.utils import tracks_to_detections
from src.evaluation.metrics import SemanticViolatingSwitchRate, ResourceEfficiencyProfile
from src.evaluation.report import generate_evaluation_report, export_report

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(name)s]   %(message)s'
)
logger = logging.getLogger(__name__)


class AsyncTaskManager:
    """Manages async tasks to prevent memory leaks and ensure proper cleanup."""
    
    def __init__(self) -> None:
        """Initialize task manager."""
        self.active_tasks: Set[asyncio.Task] = set()
        self.task_lock = asyncio.Lock()
    
    def create_task(self, coro, task_name: str = "unknown") -> asyncio.Task:
        """
        Create and track an async task.
        
        Args:
            coro: Coroutine to run
            task_name: Name for logging
            
        Returns:
            Created task
        """
        task = asyncio.create_task(self._task_wrapper(coro, task_name))
        self.active_tasks.add(task)
        # Remove task when done
        task.add_done_callback(self._remove_task)
        return task
    
    async def _task_wrapper(self, coro, task_name: str) -> Any:
        """Wrapper to handle exceptions in tasks."""
        try:
            return await coro
        except asyncio.CancelledError:
            logger.debug(f"Task '{task_name}' was cancelled")
            raise
        except Exception as e:
            logger.error(f"Task '{task_name}' failed: {e}", exc_info=True)
            return None
    
    def _remove_task(self, task: asyncio.Task) -> None:
        """Remove task from active set when done."""
        self.active_tasks.discard(task)
    
    async def cancel_track_tasks(self, track_key: Tuple[str, int]) -> None:
        """
        Cancel all tasks associated with a track.
        
        Args:
            track_key: (cam_id, track_id) tuple
        """
        async with self.task_lock:
            tasks_to_cancel = [
                task for task in self.active_tasks
                if hasattr(task, '_track_key') and task._track_key == track_key
            ]
            for task in tasks_to_cancel:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
    
    async def shutdown(self, timeout: float = 5.0) -> None:
        """
        Cancel all active tasks and wait for cleanup.
        
        Args:
            timeout: Maximum time to wait for tasks to complete
        """
        async with self.task_lock:
            tasks_to_cancel = [task for task in self.active_tasks if not task.done()]
            for task in tasks_to_cancel:
                task.cancel()
            
            if tasks_to_cancel:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*tasks_to_cancel, return_exceptions=True),
                        timeout=timeout
                    )
                except asyncio.TimeoutError:
                    logger.warning(f"Some tasks did not complete within {timeout}s timeout")
                except Exception as e:
                    logger.error(f"Error during task shutdown: {e}")
        
        self.active_tasks.clear()


class EmbeddingGenerator:
    """Simple embedding generator for vehicle re-identification."""
    
    def __init__(self) -> None:
        """Initialize embedding generator."""
        # For now, use a simple approach: extract features from cropped region
        # In production, this would use a proper re-ID model
        # OPTIMIZATION: Create executor for async operations
        import concurrent.futures
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="embedding")
    
    def shutdown(self) -> None:
        """Clean up executor resources."""
        if hasattr(self, 'executor') and self.executor:
            self.executor.shutdown(wait=True, timeout=5.0)
    
    def generate_embedding(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> np.ndarray:
        """
        Generate 768-dimensional embedding for a vehicle.
        
        Args:
            frame: Full frame image.
            bbox: Bounding box (x1, y1, x2, y2).
            
        Returns:
            768-dimensional numpy array.
        """
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure bbox is within frame bounds
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        
        if x2 <= x1 or y2 <= y1:
            # Invalid bbox, return zero vector
            return np.zeros(768, dtype=np.float32)
        
        # Crop vehicle region
        vehicle_crop = frame[y1:y2, x1:x2]
        
        if vehicle_crop.size == 0:
            return np.zeros(768, dtype=np.float32)
        
        # OPTIMIZATION: Pre-allocate arrays and use efficient numpy operations
        # Resize to fixed size for feature extraction
        vehicle_resized = cv2.resize(vehicle_crop, (224, 224))
        
        # Simple feature extraction: use histogram and spatial features
        # In production, replace with proper re-ID model (e.g., ResNet50, CLIP)
        # OPTIMIZATION: Pre-allocate feature array (96 hist + 6 spatial = 102 features)
        features = np.zeros(102, dtype=np.float32)
        feature_idx = 0
        
        # Color histogram (3 channels * 32 bins = 96 features)
        # OPTIMIZATION: Use vectorized operations where possible
        for channel in range(3):
            hist = cv2.calcHist([vehicle_resized], [channel], None, [32], [0, 256])
            hist_flat = hist.flatten()
            hist_len = len(hist_flat)
            features[feature_idx:feature_idx + hist_len] = hist_flat
            feature_idx += hist_len
        
        # Spatial features (mean, std per channel = 6 features)
        # OPTIMIZATION: Use efficient numpy operations
        mean = vehicle_resized.mean(axis=(0, 1))
        std = vehicle_resized.std(axis=(0, 1))
        features[feature_idx:feature_idx + 3] = mean
        feature_idx += 3
        features[feature_idx:feature_idx + 3] = std
        feature_idx += 3
        
        # Pad or project to 768 dimensions
        feature_vector = features[:feature_idx]  # Use only filled portion
        
        # Simple projection: repeat and normalize to get 768 dims
        # OPTIMIZATION: Use efficient numpy tile operation
        if len(feature_vector) < 768:
            # Repeat features to reach 768
            repeat_factor = (768 // len(feature_vector)) + 1
            feature_vector = np.tile(feature_vector, repeat_factor)[:768]
        elif len(feature_vector) > 768:
            # Truncate to 768
            feature_vector = feature_vector[:768]
        
        # Normalize
        # OPTIMIZATION: Use efficient numpy norm
        norm = np.linalg.norm(feature_vector)
        if norm > 0:
            feature_vector = feature_vector / norm
        
        return feature_vector.astype(np.float32)
    
    async def generate_embedding_async(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> np.ndarray:
        """
        Async version of generate_embedding for non-blocking execution.
        
        OPTIMIZATION: Runs embedding generation in executor to avoid blocking event loop.
        
        Args:
            frame: Full frame image.
            bbox: Bounding box (x1, y1, x2, y2).
            
        Returns:
            768-dimensional numpy array.
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            self.executor,
            self.generate_embedding,
            frame,
            bbox
        )


def yolo_to_supervision_detections(
    results: Optional[Results],
    vehicle_classes: List[int] = [2, 3, 5, 7]  # COCO: car, motorcycle, bus, truck
) -> Detections:
    """
    Convert YOLO Results to supervision Detections.
    
    Args:
        results: YOLO Results object (may be None).
        vehicle_classes: List of COCO class IDs for vehicles.
        
    Returns:
        supervision Detections object.
    """
    if results is None or results.boxes is None or len(results.boxes) == 0:
        return Detections.empty()
    
    # Filter for vehicle classes
    boxes = results.boxes.xyxy.cpu().numpy()
    confidences = results.boxes.conf.cpu().numpy()
    class_ids = results.boxes.cls.cpu().numpy().astype(int)
    
    # Filter by vehicle classes
    vehicle_mask = np.isin(class_ids, vehicle_classes)
    
    if not np.any(vehicle_mask):
        return Detections.empty()
    
    filtered_boxes = boxes[vehicle_mask]
    filtered_confidences = confidences[vehicle_mask]
    filtered_class_ids = class_ids[vehicle_mask]
    
    return Detections(
        xyxy=filtered_boxes,
        confidence=filtered_confidences,
        class_id=filtered_class_ids
    )


def calculate_fps(timestamps: deque) -> float:
    """
    Calculate FPS from a deque of timestamps.
    
    Args:
        timestamps: Deque of frame timestamps.
        
    Returns:
        Calculated FPS value.
    """
    if len(timestamps) < 2:
        return 0.0
    
    time_span = timestamps[-1] - timestamps[0]
    if time_span <= 0:
        return 0.0
    
    return len(timestamps) / time_span


def draw_fps_counter(frame: np.ndarray, fps: float) -> np.ndarray:
    """
    Draw FPS counter in top-left corner of frame.
    
    Args:
        frame: Input frame.
        fps: FPS value to display.
        
    Returns:
        Frame with FPS counter drawn.
    """
    fps_text = f"{fps:.0f} FPS"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    color = (0, 255, 0)  # Green
    
    # Get text size for background rectangle
    (text_width, text_height), baseline = cv2.getTextSize(fps_text, font, font_scale, thickness)
    
    # Draw background rectangle
    cv2.rectangle(
        frame,
        (10, 10),
        (20 + text_width, 20 + text_height + baseline),
        (0, 0, 0),
        -1
    )
    
    # Draw text
    cv2.putText(
        frame,
        fps_text,
        (15, 15 + text_height),
        font,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA
    )
    
    return frame


def draw_track_ids(
    frame: np.ndarray,
    detections: Detections,
    color: Tuple[int, int, int] = (255, 255, 255)
) -> np.ndarray:
    """
    Draw track IDs above bounding boxes.
    
    Args:
        frame: Input frame.
        detections: Detections object with tracker_id.
        color: Text color in BGR format.
        
    Returns:
        Frame with track IDs drawn.
    """
    if len(detections) == 0 or detections.tracker_id is None:
        return frame
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    
    for i in range(len(detections)):
        track_id = int(detections.tracker_id[i])
        bbox = detections.xyxy[i]
        
        # Position text above the bounding box (top-left corner)
        x1, y1 = int(bbox[0]), int(bbox[1])
        
        # Text content
        text = f"ID: {track_id}"
        
        # Get text size for background rectangle
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )
        
        # Draw background rectangle for better visibility
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - baseline - 5),
            (x1 + text_width + 5, y1),
            (0, 0, 0),  # Black background
            -1
        )
        
        # Draw text
        cv2.putText(
            frame,
            text,
            (x1 + 2, y1 - baseline - 2),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )
    
    return frame


async def main_loop() -> None:
    """Main async loop for vehicle tracking and semantic veto."""
    logger.info("[SYSTEM]   Initializing Hybrid Tracker...")
    
    # Load configuration
    try:
        config = load_config("config.yaml")
        logger.info("[SYSTEM]   Config Loaded: ./config.yaml")
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        raise
    
    # Initialize task manager for async task tracking
    task_manager = AsyncTaskManager()
    
    # Initialize components
    try:
        visual_engine = MultiFileVisualEngine("config.yaml")
    except Exception as e:
        logger.error(f"MultiFileVisualEngine initialization failed: {e}")
        raise
    
    try:
        orchestrator = AsyncOrchestrator()
    except Exception as e:
        logger.error(f"AsyncOrchestrator initialization failed: {e}")
        raise
    
    # Initialize evaluation metrics (Section 3.5.1)
    metrics_svsr = SemanticViolatingSwitchRate()
    metrics_resources = ResourceEfficiencyProfile(vram_constraint_mb=4096.0)  # 4GB constraint
    
    embedding_gen = EmbeddingGenerator()
    
    # Set up confusion event handler for event-triggered Slow Path
    # This will be set after track_states is initialized
    
    # Trackers are now initialized in visual_engine (OC-SORT)
    # OC-SORT uses Kalman Filter for motion association
    # State vector: X_t = [u, v, ȧ, v̇] (center x, center y, velocity x, velocity y)
    # This implements the "Motion Association" component of Phase 1 (Fast Path)
    # Access trackers via visual_engine.trackers[cam_id]
    
    # Initialize annotators with thick red border for VETO
    # Use Color objects if available, otherwise use tuples (for older supervision versions)
    annotator_kwargs = {}
    if ColorLookup is not None:
        # Use TRACK lookup since OC-SORT tracks use tracker_id (not class_id)
        annotator_kwargs['color_lookup'] = ColorLookup.TRACK
    
    # Create colors - use Color objects if available, otherwise tuples
    if Color is not None:
        veto_color = Color(r=255, g=0, b=0)  # RED for VETO
        confirm_color = Color(r=0, g=255, b=0)  # GREEN for CONFIRM
        default_color = Color(r=255, g=255, b=255)  # WHITE for default
    else:
        # Fallback to tuples for older supervision versions
        veto_color = (0, 0, 255)  # BGR format for OpenCV
        confirm_color = (0, 255, 0)
        default_color = (255, 255, 255)
    
    veto_annotator = BoxAnnotator(color=veto_color, thickness=5, **annotator_kwargs)  # RED for VETO - thick border
    confirm_annotator = BoxAnnotator(color=confirm_color, thickness=3, **annotator_kwargs)  # GREEN for CONFIRM
    default_annotator = BoxAnnotator(color=default_color, thickness=2, **annotator_kwargs)  # WHITE for default
    
    # Tentative annotator for unvalidated candidate tracklets
    # METHODOLOGY: Candidate Tracklets are tentative until SIS validation
    if Color is not None:
        tentative_color = Color(r=255, g=165, b=0)  # ORANGE for tentative
    else:
        tentative_color = (0, 165, 255)  # BGR format for OpenCV (Orange)
    tentative_annotator = BoxAnnotator(color=tentative_color, thickness=2, **annotator_kwargs)  # ORANGE for TENTATIVE
    
    # Initialize label annotator if available, otherwise use manual drawing
    label_annotator = None
    if LabelAnnotator is not None:
        try:
            label_annotator = LabelAnnotator()
        except Exception:
            label_annotator = None
    
    # Track state per camera: track_id -> {frames, bbox, last_embedding, veto_result}
    track_states: Dict[str, Dict[int, Dict]] = {}
    # Track objects per camera: track_id -> Track (for semantic governance access)
    track_objects: Dict[str, Dict[int, Track]] = {}
    for cam_config in visual_engine.camera_configs:
        track_states[cam_config["id"]] = {}
        track_objects[cam_config["id"]] = {}
    
    # Veto results cache: (cam_id, track_id) -> VetoResult
    veto_cache: Dict[Tuple[str, int], VetoResult] = {}
    
    # FPS tracking per camera: cam_id -> deque of timestamps
    fps_timestamps: Dict[str, deque] = {}
    for cam_config in visual_engine.camera_configs:
        fps_timestamps[cam_config["id"]] = deque(maxlen=30)  # Track last 30 frames
    
    # Set up confusion handler for visual engine (event-triggered Slow Path)
    # Note: track_states will be populated during main loop, handler accesses it dynamically
    def sync_confusion_handler(cam_id: str, confusion_event: Dict[str, Any], frames: List[np.ndarray], vector: np.ndarray) -> None:
        """Synchronous wrapper for confusion handler - triggers async Slow Path."""
        track_id = confusion_event["track_id"]
        track_key = (cam_id, track_id)
        
        # Get proper embedding for this track from track state (if available)
        actual_vector = vector
        actual_frames = frames
        
        # Access track_states from outer scope
        if cam_id in track_states and track_id in track_states[cam_id]:
            track_state = track_states[cam_id][track_id]
            if track_state.get("last_embedding") is not None:
                actual_vector = track_state["last_embedding"]
            if track_state.get("frames_original"):
                # FIX: Copy frames to avoid memory leak
                actual_frames = [f.copy() for f in track_state["frames_original"][-5:]]
        
        # Schedule async SIS extraction (event-triggered Slow Path) with proper error handling
        logger.info(f"[CONFUSION] Event detected for Track #{track_id} ({cam_id}): {confusion_event.get('confusion_types', [])}")
        
        async def handle_confusion_safe():
            """Wrapper with timeout and error handling."""
            try:
                return await asyncio.wait_for(
                    orchestrator.handle_confusion_event(
                        cam_id=cam_id,
                        track_id=track_id,
                        confusion_event=confusion_event,
                        track_frames=actual_frames,
                        track_vector=actual_vector
                    ),
                    timeout=30.0  # 30 second timeout
                )
            except asyncio.TimeoutError:
                logger.error(f"Confusion event handling timed out for Track #{track_id} ({cam_id})")
                return None
            except Exception as e:
                logger.error(f"Error handling confusion event for Track #{track_id} ({cam_id}): {e}", exc_info=True)
                return None
        
        # FIX: Use task manager to track and manage task lifecycle
        task = task_manager.create_task(handle_confusion_safe(), f"confusion_{cam_id}_{track_id}")
        task._track_key = track_key  # Tag task with track key for cancellation
    
    visual_engine.set_confusion_handler(sync_confusion_handler)
    
    # Display optimization: counter for skipping frames
    display_counter = 0
    display_skip = 5  # OPTIMIZATION: Display every 5th frame (reduced from 2) to improve performance
    
    # Metrics recording counters
    metrics_record_counter = 0
    metrics_record_interval = 30  # Record metrics every 30 frames
    
    # FIX: Track state cleanup - limit size and clean periodically
    track_state_cleanup_counter = 0
    track_state_cleanup_interval = 300  # Clean every 300 frames (~10 seconds at 30 FPS)
    max_tracks_per_camera = 100  # Maximum tracks to keep per camera
    
    try:
        frame_generator = visual_engine.read_frame()
        
        while True:
            # Collect frames from all 3 cameras
            camera_frames: Dict[str, Tuple[np.ndarray, Detections]] = {}
            
            for _ in range(3):  # Read one frame from each camera
                try:
                    # Unpack frame generator: now includes tracks (confusion events handled internally)
                    cam_id, frame_original, frame_resized, yolo_results, tracks = next(frame_generator)
                    
                    # Update FPS tracking
                    current_time = time.perf_counter()
                    fps_timestamps[cam_id].append(current_time)
                    
                    # Convert tracks to Detections format for visualization
                    try:
                        tracked_detections = tracks_to_detections(tracks)
                    except Exception as e:
                        logger.error(f"Failed to convert tracks to Detections for {cam_id}: {e}")
                        tracked_detections = Detections.empty()
                    
                    # Store track objects for semantic governance access
                    for track in tracks:
                        if track.state != 'deleted':
                            track_objects[cam_id][track.track_id] = track
                    
                    camera_frames[cam_id] = (frame_resized, tracked_detections)
                    
                    # Process tracks for this camera
                    # METHODOLOGY: OC-SORT proposes associations (Candidate Tracklets τ_cand)
                    # These are tentative until semantically validated
                    if len(tracked_detections) > 0:
                        # Iterate over all detections
                        for i in range(len(tracked_detections)):
                            track_id = int(tracked_detections.tracker_id[i]) if tracked_detections.tracker_id is not None else None
                            
                            if track_id is None:
                                continue
                            
                            # Initialize track state if needed
                            if track_id not in track_states[cam_id]:
                                track_states[cam_id][track_id] = {
                                    "frames_original": [],
                                    "frames_resized": [],
                                    "bbox": None,
                                    "last_embedding": None,
                                    "veto_result": None,
                                    "is_validated": False,  # Track is tentative until SIS validation
                                    "association_validation_task": None,
                                    "embedding_task": None  # Async embedding generation task
                                }
                            
                            # OPTIMIZATION: Cache track state in local variable to avoid repeated dictionary lookups
                            track_state = track_states[cam_id][track_id]
                            
                            # Get bbox (in resized frame coordinates)
                            bbox_resized = tracked_detections.xyxy[i]  # (x1, y1, x2, y2) in resized frame
                            track_state["bbox"] = bbox_resized
                            
                            # Calculate scale factors to convert bbox from resized to original
                            orig_h, orig_w = frame_original.shape[:2]
                            resized_h, resized_w = frame_resized.shape[:2]
                            scale_x = orig_w / resized_w
                            scale_y = orig_h / resized_h
                            
                            # Convert bbox to original frame coordinates
                            bbox_original = (
                                int(bbox_resized[0] * scale_x),
                                int(bbox_resized[1] * scale_y),
                                int(bbox_resized[2] * scale_x),
                                int(bbox_resized[3] * scale_y)
                            )
                            
                            # OPTIMIZATION: Only crop from original frame when needed for SIS validation
                            # Crop only every 10 frames (when accumulating for full SIS validation)
                            # This reduces memory allocations and copy operations by 90%
                            frame_count = len(track_state["frames_resized"])
                            should_crop_original = (frame_count % 10 == 0)  # Every 10 frames
                            should_store_frame = (frame_count % 10 == 0)  # Only every 10 frames
                            
                            if should_store_frame:
                                # FIX: Copy frame to avoid memory leak from numpy views
                                # Store frame copy when needed for SIS validation
                                track_state["frames_resized"].append(frame_resized.copy())
                            
                            # Only crop from original when needed
                            if should_crop_original:
                                x1, y1, x2, y2 = bbox_original
                                # Ensure bbox is within frame bounds
                                x1 = max(0, min(x1, orig_w))
                                y1 = max(0, min(y1, orig_h))
                                x2 = max(0, min(x2, orig_w))
                                y2 = max(0, min(y2, orig_h))
                                
                                if x2 > x1 and y2 > y1:
                                    # FIX: Copy frame crop to avoid memory leak from numpy views
                                    # Views keep reference to entire original frame, causing memory retention
                                    vehicle_crop = frame_original[y1:y2, x1:x2].copy()
                                    track_state["frames_original"].append(vehicle_crop)
                                else:
                                    # Invalid bbox, but continue (don't skip frame, just skip cropping)
                                    pass
                            
                            # OPTIMIZATION: Limit frame cache size (keep last 5 frames instead of 10)
                            # More aggressive reduction to save memory and reduce processing
                            if len(track_state["frames_original"]) > 5:
                                track_state["frames_original"] = track_state["frames_original"][-5:]
                            if len(track_state["frames_resized"]) > 5:
                                track_state["frames_resized"] = track_state["frames_resized"][-5:]
                            
                            # Generate embedding for association validation
                            # METHODOLOGY: Validate associations in real-time when OC-SORT proposes them
                            # OPTIMIZATION: Generate embedding only every 5 frames or when needed (80% reduction)
                            # OPTIMIZATION: Use async version to avoid blocking the event loop
                            should_generate_embedding = (
                                len(track_state["frames_resized"]) % 5 == 0  # Every 5 frames
                                or track_state.get("last_embedding") is None  # First time
                            )
                            
                            if should_generate_embedding:
                                # Schedule async embedding generation (non-blocking)
                                if track_state.get("embedding_task") is None:
                                    track_key = (cam_id, track_id)
                                    async def generate_embedding_safe():
                                        try:
                                            return await asyncio.wait_for(
                                                embedding_gen.generate_embedding_async(frame_resized, bbox_resized),
                                                timeout=10.0  # 10 second timeout
                                            )
                                        except asyncio.TimeoutError:
                                            logger.warning(f"Embedding generation timed out for track {track_id}")
                                            return None
                                        except Exception as e:
                                            logger.error(f"Embedding generation error for track {track_id}: {e}")
                                            return None
                                    
                                    task = task_manager.create_task(generate_embedding_safe(), f"embedding_{cam_id}_{track_id}")
                                    task._track_key = track_key
                                    track_state["embedding_task"] = task
                                # Try to get result if task is done
                                if track_state["embedding_task"].done():
                                    try:
                                        embedding = track_state["embedding_task"].result()
                                        if embedding is not None:
                                            track_state["last_embedding"] = embedding
                                        track_state["embedding_task"] = None
                                    except Exception as e:
                                        logger.error(f"Embedding generation error for track {track_id}: {e}")
                                        track_state["embedding_task"] = None
                                    embedding = track_state.get("last_embedding")
                                else:
                                    # Task still running, use cached embedding
                                    embedding = track_state.get("last_embedding")
                            else:
                                # Reuse last embedding (much faster)
                                embedding = track_state.get("last_embedding")
                                if embedding is None:
                                    # Fallback: schedule async generation if somehow missing
                                    if track_state.get("embedding_task") is None:
                                        track_key = (cam_id, track_id)
                                        async def generate_embedding_safe():
                                            try:
                                                return await asyncio.wait_for(
                                                    embedding_gen.generate_embedding_async(frame_resized, bbox_resized),
                                                    timeout=10.0
                                                )
                                            except Exception as e:
                                                logger.error(f"Embedding generation error for track {track_id}: {e}")
                                                return None
                                        
                                        task = task_manager.create_task(generate_embedding_safe(), f"embedding_{cam_id}_{track_id}")
                                        task._track_key = track_key
                                        track_state["embedding_task"] = task
                                    # Use None for now, will be available next frame
                                    embedding = None
                            
                            # REAL-TIME ASSOCIATION VALIDATION
                            # Check if this is a new association or continuation
                            # If track is not validated, check semantic constraint
                            if not track_state.get("is_validated", False) and embedding is not None:
                                # Track is still tentative - validate association
                                if track_state["frames_original"]:
                                    # We have at least one frame - can attempt validation
                                    # OPTIMIZATION: Copy only when needed for VLM (it may modify the array)
                                    vehicle_crop = track_state["frames_original"][-1].copy() if hasattr(track_state["frames_original"][-1], 'copy') else track_state["frames_original"][-1]
                                    
                                    # Validate association (non-blocking) with timeout and error handling
                                    if track_state.get("association_validation_task") is None:
                                        track_key = (cam_id, track_id)
                                        async def validate_association_safe():
                                            try:
                                                return await asyncio.wait_for(
                                                    orchestrator.validate_association(
                                                        cam_id, track_id, embedding, vehicle_crop
                                                    ),
                                                    timeout=15.0  # 15 second timeout
                                                )
                                            except asyncio.TimeoutError:
                                                logger.warning(f"Association validation timed out for track {track_id}")
                                                return None
                                            except Exception as e:
                                                logger.error(f"Association validation error for track {track_id}: {e}")
                                                return None
                                        
                                        validation_task = task_manager.create_task(
                                            validate_association_safe(),
                                            f"validation_{cam_id}_{track_id}"
                                        )
                                        validation_task._track_key = track_key
                                        track_state["association_validation_task"] = validation_task
                            
                            # Generate embedding periodically (every 10 frames) for full SIS validation
                            # OPTIMIZATION: Use cached track_state variable
                            if len(track_state["frames_resized"]) % 10 == 0 and embedding is not None:
                                # Only create veto_task if one doesn't already exist
                                # Check if existing task is done and can be replaced
                                should_create_task = False
                                if "veto_task" not in track_state:
                                    should_create_task = True
                                elif track_state["veto_task"].done():
                                    # Existing task is done - check result and clean up first
                                    try:
                                        old_result = track_state["veto_task"].result()
                                        # Clean up old task
                                        del track_state["veto_task"]
                                        # If old result was None (not ready), can create new task
                                        # Track may have become stable since last attempt
                                        if old_result is None:
                                            should_create_task = True
                                        # If old result was error (None from exception), can retry
                                        # Note: CONFIRM_MATCH and VETO_ID_SWITCH are handled above, won't reach here
                                    except Exception:
                                        # Old task had exception, clean up and can create new
                                        del track_state["veto_task"]
                                        should_create_task = True
                                
                                if should_create_task:
                                    # Create Candidate Tracklet (τ_cand) - tentative until SIS validation
                                    # As per methodology: "Candidate Tracklets are tentative and subject to SIS validation"
                                    # OPTIMIZATION: Only use available frames (reduced to 5 max)
                                    available_frames = track_state["frames_original"][-5:] if track_state["frames_original"] else []
                                    
                                    # Only create tracklet if we have frames
                                    if available_frames:
                                        # OPTIMIZATION: Copy frames only when needed for VLM processing
                                        frames_copy = [f.copy() if hasattr(f, 'copy') else f for f in available_frames]
                                        tracklet: Tracklet = {
                                            "track_id": track_id,
                                            "frames": frames_copy,
                                            "vector": embedding,
                                            "bbox": {
                                                "x1": float(bbox_resized[0]),
                                                "y1": float(bbox_resized[1]),
                                                "x2": float(bbox_resized[2]),
                                                "y2": float(bbox_resized[3])
                                            },
                                            "cam_id": cam_id,  # Camera identifier for logging
                                            "is_tentative": not track_state.get("is_validated", False)
                                        }
                                        
                                        # Ingest tracklet for full SIS validation (non-blocking) with timeout
                                        track_key = (cam_id, track_id)
                                        async def ingest_tracklet_safe():
                                            try:
                                                return await asyncio.wait_for(
                                                    orchestrator.ingest_tracklet(tracklet),
                                                    timeout=30.0  # 30 second timeout for full SIS validation
                                                )
                                            except asyncio.TimeoutError:
                                                logger.warning(f"SIS validation timed out for track {track_id}")
                                                return None
                                            except Exception as e:
                                                logger.error(f"SIS validation error for track {track_id}: {e}")
                                                return None
                                        
                                        veto_task = task_manager.create_task(
                                            ingest_tracklet_safe(),
                                            f"veto_{cam_id}_{track_id}"
                                        )
                                        veto_task._track_key = track_key
                                        track_state["veto_task"] = veto_task
                    
                    # Clean up old tracks (remove tracks not in current detections)
                    current_track_ids = set()
                    if len(tracked_detections) > 0 and tracked_detections.tracker_id is not None:
                        for i in range(len(tracked_detections)):
                            current_track_ids.add(int(tracked_detections.tracker_id[i]))
                    
                    # Remove stale tracks with proper cleanup
                    stale_tracks = [
                        tid for tid in track_states[cam_id].keys()
                        if tid not in current_track_ids
                    ]
                    for tid in stale_tracks:
                        track_key = (cam_id, tid)
                        
                        # Cancel associated async tasks
                        asyncio.create_task(task_manager.cancel_track_tasks(track_key))
                        
                        # Clean up track state tasks
                        if tid in track_states[cam_id]:
                            track_state = track_states[cam_id][tid]
                            # Cancel pending tasks
                            for task_key in ["embedding_task", "association_validation_task", "veto_task"]:
                                task = track_state.get(task_key)
                                if task and not task.done():
                                    task.cancel()
                        
                        # FIX: reset_track is now async
                        asyncio.create_task(orchestrator.reset_track(tid, cam_id))
                        del track_states[cam_id][tid]
                        # Remove from veto cache
                        if track_key in veto_cache:
                            del veto_cache[track_key]
                
                except StopIteration:
                    # Generator exhausted, restart
                    frame_generator = visual_engine.read_frame()
                    continue
                except Exception as e:
                    logger.error(f"Frame reading error: {e}")
                    raise
            
            # OPTIMIZATION: Yield control to event loop periodically to allow async tasks to complete
            await asyncio.sleep(0)  # Yield to event loop
            
            # FIX: Periodic track state cleanup to prevent unbounded growth
            track_state_cleanup_counter += 1
            if track_state_cleanup_counter >= track_state_cleanup_interval:
                track_state_cleanup_counter = 0
                for cam_id in track_states:
                    # Limit number of tracks per camera
                    if len(track_states[cam_id]) > max_tracks_per_camera:
                        # Remove oldest tracks (by track_id, assuming lower IDs are older)
                        track_ids = sorted(track_states[cam_id].keys())
                        tracks_to_remove = track_ids[:-max_tracks_per_camera]
                        for tid in tracks_to_remove:
                            track_key = (cam_id, tid)
                            # Cancel associated tasks
                            asyncio.create_task(task_manager.cancel_track_tasks(track_key))
                            # Clean up state
                            if tid in track_states[cam_id]:
                                track_state = track_states[cam_id][tid]
                                # Cancel pending tasks
                                for task_key in ["embedding_task", "association_validation_task", "veto_task"]:
                                    task = track_state.get(task_key)
                                    if task and not task.done():
                                        task.cancel()
                                # Clear frame references
                                track_state.get("frames_original", []).clear()
                                track_state.get("frames_resized", []).clear()
                                del track_states[cam_id][tid]
                            # Remove from veto cache
                            if track_key in veto_cache:
                                del veto_cache[track_key]
                            # Reset in orchestrator
                            asyncio.create_task(orchestrator.reset_track(tid, cam_id))
                        logger.info(f"[CLEANUP] Removed {len(tracks_to_remove)} old tracks from {cam_id}")
            
            # Record metrics periodically
            metrics_record_counter += 1
            if metrics_record_counter >= metrics_record_interval:
                metrics_record_counter = 0
                
                # Record VRAM usage
                if torch.cuda.is_available():
                    vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
                    metrics_resources.record_vram_usage(vram_mb)
                
                # Record FPS (average across all cameras)
                avg_fps = 0.0
                for cam_id in fps_timestamps:
                    fps = calculate_fps(fps_timestamps[cam_id])
                    if fps > 0:
                        avg_fps += fps
                if len(fps_timestamps) > 0:
                    avg_fps /= len(fps_timestamps)
                    if avg_fps > 0:
                        metrics_resources.record_fps(avg_fps)
            
            # Check for completed association validation tasks (non-blocking)
            # FIX: Update veto cache atomically with validation results
            for cam_id in track_states:
                for track_id, state in list(track_states[cam_id].items()):
                    if "association_validation_task" in state and state["association_validation_task"] is not None:
                        validation_task = state["association_validation_task"]
                        if validation_task.done():
                            try:
                                validation_result = validation_task.result()
                                track_key = (cam_id, track_id)
                                
                                if validation_result is not None:
                                    # FIX: Update veto cache atomically with state
                                    if validation_result == VetoResult.CONFIRM_MATCH:
                                        state["is_validated"] = True
                                        # Update cache to reflect validated state
                                        veto_cache[track_key] = VetoResult.CONFIRM_MATCH
                                        # OPTIMIZATION: Reduce logging frequency - log only every 10th validation
                                        if track_id % 10 == 0:
                                            logger.info(f"[ASSOCIATION] Track #{track_id} ({cam_id}) association VALIDATED")
                                    elif validation_result == VetoResult.VETO_ID_SWITCH:
                                        state["is_validated"] = False
                                        # FIX: Update cache atomically
                                        veto_cache[track_key] = VetoResult.VETO_ID_SWITCH
                                        state["veto_result"] = VetoResult.VETO_ID_SWITCH
                                        # OPTIMIZATION: Always log vetoes (important events)
                                        logger.warning(f"[ASSOCIATION] Track #{track_id} ({cam_id}) association VETOED")
                            except Exception as e:
                                logger.error(f"Association validation task failed for {cam_id} track {track_id}: {e}")
                            finally:
                                # Clean up task reference
                                state["association_validation_task"] = None
                    
                    # Check for completed full SIS validation tasks (non-blocking)
                    if "veto_task" in state:
                        veto_task = state["veto_task"]
                        if veto_task.done():
                            try:
                                veto_result = veto_task.result()
                                track_key = (cam_id, track_id)
                                
                                if veto_result is not None:
                                    # FIX: Update veto cache atomically with state
                                    veto_cache[track_key] = veto_result
                                    state["veto_result"] = veto_result
                                    
                                    # Update validation status based on full SIS validation
                                    if veto_result == VetoResult.CONFIRM_MATCH:
                                        # Orchestrator should have already set track_validated[track_key] = True in _process_track_with_sis
                                        # Verify orchestrator status (source of truth)
                                        orchestrator_validated = orchestrator.is_track_validated(cam_id, track_id)
                                        
                                        if orchestrator_validated:
                                            state["is_validated"] = True
                                            logger.info(f"[SIS] Track #{track_id} ({cam_id}) fully VALIDATED by SIS")
                                        else:
                                            # Mismatch: orchestrator says not validated, but we got CONFIRM_MATCH
                                            # This shouldn't happen, but trust orchestrator (source of truth)
                                            logger.error(f"[SIS] Status mismatch for track {track_id} ({cam_id}): got CONFIRM_MATCH but orchestrator says not validated. Trusting orchestrator.")
                                            state["is_validated"] = False
                                            # Don't force-set orchestrator - it's the source of truth
                                    elif veto_result == VetoResult.VETO_ID_SWITCH:
                                        state["is_validated"] = False
                                        logger.warning(f"[SIS] Track #{track_id} ({cam_id}) VETOED by SIS")
                                        
                                        # Record semantic violation for SVSR metric
                                        # Get SIS information from orchestrator if available
                                        sis_info = orchestrator.get_veto_sis_info(cam_id, track_id)
                                        if sis_info:
                                            old_sis, new_sis = sis_info
                                            metrics_svsr.record_id_switch(old_sis, new_sis, was_vetoed=True)
                                        else:
                                            # Fallback: record without SIS details
                                            metrics_svsr.record_id_switch(None, None, was_vetoed=True)
                                else:
                                    # None means track not stable yet OR validation not triggered
                                    # Don't mark as failed - just wait for next attempt
                                    # This is correct per methodology: tracks are probationary until stable
                                    if track_state.get("frames_resized", []):
                                        frame_count = len(track_state["frames_resized"])
                                        if frame_count > 10:
                                            # Track should be stable, but got None - might be retry limit reached
                                            logger.debug(f"[SIS] Track #{track_id} ({cam_id}) validation returned None (may not be stable yet or retry limit reached)")
                                    # Don't set is_validated = False here - leave it as is (probationary)
                                    # Methodology: Tracks remain probationary until Semantic Gate evaluation completes
                            except Exception as e:
                                logger.error(f"Veto task failed for {cam_id} track {track_id}: {e}")
                                # On exception, mark as not validated
                                state["is_validated"] = False
                            finally:
                                # Clean up task reference
                                del state["veto_task"]
            
            # OPTIMIZATION: Only visualize when displaying (every display_skip frames)
            # This reduces visualization overhead by 80% (since display_skip=5)
            display_counter += 1
            should_display = (display_counter % display_skip == 0)
            
            # If we have frames from all cameras, visualize
            if len(camera_frames) == 3 and should_display:
                annotated_frames: List[np.ndarray] = []
                
                for cam_id in ["cam_01", "cam_02", "cam_03"]:
                    if cam_id not in camera_frames:
                        continue
                    
                    frame, tracked_detections = camera_frames[cam_id]
                    # OPTIMIZATION: Only copy frame when actually displaying
                    annotated_frame = frame.copy()
                    
                    # Calculate and draw FPS counter
                    fps = calculate_fps(fps_timestamps[cam_id])
                    annotated_frame = draw_fps_counter(annotated_frame, fps)
                    
                    # Annotate each detection
                    # METHODOLOGY: Candidate Tracklets are tentative until SIS validation
                    # Show validated tracks normally, tentative tracks with different styling
                    # OPTIMIZATION: Only build visualization lists when displaying
                    if len(tracked_detections) > 0:
                        # Build separate detection lists by validation status and veto result
                        veto_xyxy = []
                        veto_tracker_id = []
                        veto_class_id = []
                        confirm_xyxy = []
                        confirm_tracker_id = []
                        confirm_class_id = []
                        tentative_xyxy = []  # Tentative (unvalidated) tracks
                        tentative_tracker_id = []
                        tentative_class_id = []
                        default_xyxy = []
                        default_tracker_id = []
                        default_class_id = []
                        
                        for i in range(len(tracked_detections)):
                            if tracked_detections.tracker_id is None:
                                continue
                            
                            track_id = int(tracked_detections.tracker_id[i])
                            cache_key = (cam_id, track_id)
                            
                            # Get class_id if available
                            class_id = None
                            if tracked_detections.class_id is not None and len(tracked_detections.class_id) > i:
                                class_id = int(tracked_detections.class_id[i])
                            
                            # Check if track is validated (no longer tentative)
                            is_validated = False
                            if track_id in track_states.get(cam_id, {}):
                                track_state = track_states[cam_id][track_id]
                                is_validated = track_state.get("is_validated", False)
                            
                            # Get veto result from cache
                            veto_result = veto_cache.get(cache_key)
                            
                            # Categorize by validation status and veto result
                            # METHODOLOGY: Tracks are tentative until SIS validation
                            if not is_validated:
                                # Track is still tentative (candidate tracklet)
                                tentative_xyxy.append(tracked_detections.xyxy[i])
                                tentative_tracker_id.append(track_id)
                                if class_id is not None:
                                    tentative_class_id.append(class_id)
                            elif veto_result == VetoResult.VETO_ID_SWITCH:
                                # Validated but vetoed (association severed)
                                veto_xyxy.append(tracked_detections.xyxy[i])
                                veto_tracker_id.append(track_id)
                                if class_id is not None:
                                    veto_class_id.append(class_id)
                            elif veto_result == VetoResult.CONFIRM_MATCH:
                                # Validated and confirmed
                                confirm_xyxy.append(tracked_detections.xyxy[i])
                                confirm_tracker_id.append(track_id)
                                if class_id is not None:
                                    confirm_class_id.append(class_id)
                            else:
                                # Validated but no veto result yet (default)
                                default_xyxy.append(tracked_detections.xyxy[i])
                                default_tracker_id.append(track_id)
                                if class_id is not None:
                                    default_class_id.append(class_id)
                        
                        # Annotate in order: tentative, default, confirm, veto (so veto appears on top)
                        # METHODOLOGY: Show tentative tracks (candidate tracklets) with distinct styling
                        if tentative_xyxy:
                            tentative_detections = Detections(
                                xyxy=np.array(tentative_xyxy),
                                tracker_id=np.array(tentative_tracker_id) if tentative_tracker_id else None,
                                class_id=np.array(tentative_class_id) if tentative_class_id else None
                            )
                            annotated_frame = tentative_annotator.annotate(
                                scene=annotated_frame,
                                detections=tentative_detections
                            )
                        if default_xyxy:
                            default_detections = Detections(
                                xyxy=np.array(default_xyxy),
                                tracker_id=np.array(default_tracker_id) if default_tracker_id else None,
                                class_id=np.array(default_class_id) if default_class_id else None
                            )
                            annotated_frame = default_annotator.annotate(
                                scene=annotated_frame,
                                detections=default_detections
                            )
                        if confirm_xyxy:
                            confirm_detections = Detections(
                                xyxy=np.array(confirm_xyxy),
                                tracker_id=np.array(confirm_tracker_id) if confirm_tracker_id else None,
                                class_id=np.array(confirm_class_id) if confirm_class_id else None
                            )
                            annotated_frame = confirm_annotator.annotate(
                                scene=annotated_frame,
                                detections=confirm_detections
                            )
                        if veto_xyxy:
                            veto_detections = Detections(
                                xyxy=np.array(veto_xyxy),
                                tracker_id=np.array(veto_tracker_id) if veto_tracker_id else None,
                                class_id=np.array(veto_class_id) if veto_class_id else None
                            )
                            annotated_frame = veto_annotator.annotate(
                                scene=annotated_frame,
                                detections=veto_detections
                            )
                        
                        # Draw track IDs above all bounding boxes
                        # Combine all detections for label drawing
                        all_xyxy = []
                        all_tracker_id = []
                        all_class_id = []
                        all_labels = []  # Labels with validation status
                        
                        if tentative_xyxy:
                            all_xyxy.extend(tentative_xyxy)
                            all_tracker_id.extend(tentative_tracker_id)
                            # Mark tentative tracks with "Verifying..." to show they're probationary (methodology Section 3.5.2)
                            all_labels.extend([f"Verifying... (ID: {tid})" for tid in tentative_tracker_id])
                            if tentative_class_id:
                                all_class_id.extend(tentative_class_id)
                        
                        if default_xyxy:
                            all_xyxy.extend(default_xyxy)
                            all_tracker_id.extend(default_tracker_id)
                            all_labels.extend([f"ID: {tid}" for tid in default_tracker_id])
                            if default_class_id:
                                all_class_id.extend(default_class_id)
                        
                        if confirm_xyxy:
                            all_xyxy.extend(confirm_xyxy)
                            all_tracker_id.extend(confirm_tracker_id)
                            all_labels.extend([f"ID: {tid}✓" for tid in confirm_tracker_id])  # Checkmark for validated
                            if confirm_class_id:
                                all_class_id.extend(confirm_class_id)
                        
                        if veto_xyxy:
                            all_xyxy.extend(veto_xyxy)
                            all_tracker_id.extend(veto_tracker_id)
                            all_labels.extend([f"ID: {tid}✗" for tid in veto_tracker_id])  # X for vetoed
                            if veto_class_id:
                                all_class_id.extend(veto_class_id)
                        
                        if all_xyxy:
                            all_detections = Detections(
                                xyxy=np.array(all_xyxy),
                                tracker_id=np.array(all_tracker_id) if all_tracker_id else None,
                                class_id=np.array(all_class_id) if all_class_id else None
                            )
                            
                            # Use LabelAnnotator if available, otherwise use manual drawing
                            if label_annotator is not None:
                                # Use labels with validation status
                                annotated_frame = label_annotator.annotate(
                                    scene=annotated_frame,
                                    detections=all_detections,
                                    labels=all_labels
                                )
                            else:
                                # Manual drawing with OpenCV - use different colors for validation status
                                # Draw tentative tracks with orange text
                                if tentative_xyxy:
                                    tentative_detections = Detections(
                                        xyxy=np.array(tentative_xyxy),
                                        tracker_id=np.array(tentative_tracker_id) if tentative_tracker_id else None,
                                        class_id=np.array(tentative_class_id) if tentative_class_id else None
                                    )
                                    annotated_frame = draw_track_ids(
                                        annotated_frame,
                                        tentative_detections,
                                        color=(0, 165, 255)  # Orange for tentative
                                    )
                                # Draw validated tracks with white text
                                validated_xyxy = default_xyxy + confirm_xyxy + veto_xyxy
                                validated_tracker_id = default_tracker_id + confirm_tracker_id + veto_tracker_id
                                validated_class_id = (default_class_id or []) + (confirm_class_id or []) + (veto_class_id or [])
                                if validated_xyxy:
                                    validated_detections = Detections(
                                        xyxy=np.array(validated_xyxy),
                                        tracker_id=np.array(validated_tracker_id) if validated_tracker_id else None,
                                        class_id=np.array(validated_class_id) if validated_class_id else None
                                    )
                                    annotated_frame = draw_track_ids(
                                        annotated_frame,
                                        validated_detections,
                                        color=(255, 255, 255)  # White for validated
                                    )
                    
                    annotated_frames.append(annotated_frame)
                
                # Stack frames horizontally
                if len(annotated_frames) == 3:
                    combined_frame = cv2.hconcat(annotated_frames)
                    
                    # Display the combined frame (already checked should_display above)
                    cv2.imshow("Multi-Camera Vehicle Tracker", combined_frame)
                    
                    # Break on 'q' key
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
    
    except KeyboardInterrupt:
        logger.info("\nShutting down...")
    finally:
        # Cleanup: Cancel all async tasks first
        logger.info("[CLEANUP] Shutting down async tasks...")
        try:
            await task_manager.shutdown(timeout=5.0)
        except Exception as e:
            logger.error(f"Error during task shutdown: {e}")
        
        # Cleanup: Shutdown embedding generator executor
        logger.info("[CLEANUP] Shutting down embedding generator...")
        try:
            embedding_gen.shutdown()
        except Exception as e:
            logger.error(f"Error shutting down embedding generator: {e}")
        
        # Generate and export evaluation report
        logger.info("[EVAL]    Generating evaluation report...")
        try:
            evaluation_report = generate_evaluation_report(metrics_svsr, metrics_resources)
            
            # Print summary
            logger.info("[EVAL]    ===== Evaluation Report Summary =====")
            logger.info(f"[EVAL]    SVSR: {evaluation_report['svsr']['svsr_percentage']:.2f}%")
            logger.info(f"[EVAL]    Total ID Switches: {evaluation_report['svsr']['total_id_switches']}")
            logger.info(f"[EVAL]    Semantic Violations: {evaluation_report['svsr']['semantic_violations']}")
            
            resource_report = evaluation_report['resource_efficiency']
            logger.info(f"[EVAL]    Max VRAM: {resource_report['vram_stats'].get('max_mb', 0):.2f} MB")
            logger.info(f"[EVAL]    Mean FPS: {resource_report['fps_stats'].get('mean_fps', 0):.2f}")
            logger.info(f"[EVAL]    Constraint Met: {resource_report['constraint_validation']['constraint_met']}")
            logger.info("[EVAL]    ======================================")
            
            # Export to file
            export_report(evaluation_report, "evaluation_report.json")
        except Exception as e:
            logger.error(f"Failed to generate evaluation report: {e}")
        
        # Cleanup
        logger.info("[CLEANUP] Releasing resources...")
        try:
            visual_engine.release()
        except Exception as e:
            logger.error(f"Error releasing visual engine: {e}")
        
        try:
            cv2.destroyAllWindows()
        except Exception as e:
            logger.error(f"Error destroying windows: {e}")
        
        logger.info("[CLEANUP] Shutdown complete.")


def main() -> None:
    """Entry point."""
    asyncio.run(main_loop())


if __name__ == "__main__":
    main()
