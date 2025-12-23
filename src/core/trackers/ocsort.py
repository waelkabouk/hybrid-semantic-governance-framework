"""
OC-SORT (Observation-Centric SORT) Tracker Implementation.

This is a local white-box implementation of OC-SORT for semantic governance.
Based on the official OC-SORT implementation: https://github.com/noahcao/OC_SORT

Key features:
- Observation-centric association strategy
- Kalman Filter for motion prediction
- Linear Assignment Problem (LAP) for optimal matching
- Mutable track objects for semantic governance
"""

from typing import List, Tuple, Optional, Dict, Callable, Any
from dataclasses import dataclass, field
import numpy as np
from filterpy.kalman import KalmanFilter
from lap import lapjv
import logging

logger = logging.getLogger(__name__)


@dataclass
class Track:
    """
    Track object representing a single tracked vehicle.
    
    Mutable dataclass to allow semantic governor to modify track properties.
    """
    track_id: int
    kalman: KalmanFilter
    bbox: np.ndarray  # [x1, y1, x2, y2]
    score: float  # Detection confidence
    frame_id: int  # Last seen frame
    state: str = 'tentative'  # 'tentative', 'confirmed', 'deleted'
    age: int = 1  # Frames since creation
    hits: int = 1  # Number of matches
    time_since_update: int = 0  # Frames since last update
    history: List[np.ndarray] = field(default_factory=list)  # Bbox history
    
    def __post_init__(self):
        """Initialize history with first bbox."""
        if len(self.history) == 0:
            self.history.append(self.bbox.copy())


class OCSort:
    """
    OC-SORT (Observation-Centric SORT) Tracker.
    
    Implements observation-centric association strategy for robust multi-object tracking.
    Provides mutable track objects for semantic governance integration.
    """
    
    def __init__(
        self,
        det_thresh: float = 0.4,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        delta_t: float = 1.0,
        uncertainty_threshold: float = 100.0
    ):
        """
        Initialize OC-SORT tracker.
        
        Args:
            det_thresh: Detection confidence threshold
            max_age: Maximum frames a track can be missing before deletion
            min_hits: Minimum hits required for track confirmation
            iou_threshold: IoU threshold for association
            delta_t: Time step (typically 1.0 for frame-based tracking)
            uncertainty_threshold: Threshold for Kalman filter uncertainty (for confusion detection)
        """
        self.det_thresh = det_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.delta_t = delta_t
        self.uncertainty_threshold = uncertainty_threshold
        
        # Track management
        self.tracks: List[Track] = []
        self.track_id_counter = 1
        self.frame_count = 0
        
        # Track ID mapping for force_id_switch
        self.track_id_map: Dict[int, Track] = {}  # track_id -> Track
        
    def _create_kalman_filter(self, bbox: np.ndarray) -> KalmanFilter:
        """
        Create Kalman Filter for a track.
        
        State vector: [center_x, center_y, velocity_x, velocity_y]
        Observation: [center_x, center_y]
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Initialized KalmanFilter instance
        """
        kf = KalmanFilter(dim_x=4, dim_z=2)
        
        # Calculate center and area
        center_x = (bbox[0] + bbox[2]) / 2.0
        center_y = (bbox[1] + bbox[3]) / 2.0
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        area = width * height
        
        # Initialize state: [center_x, center_y, velocity_x, velocity_y]
        kf.x = np.array([center_x, center_y, 0.0, 0.0], dtype=np.float32)
        
        # State transition matrix (constant velocity model)
        kf.F = np.array([
            [1, 0, self.delta_t, 0],
            [0, 1, 0, self.delta_t],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)
        
        # Measurement matrix (observe center position only)
        kf.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)
        
        # Covariance matrices
        kf.P *= 1000.0  # Initial uncertainty (high)
        kf.R = np.eye(2) * 10.0  # Measurement noise
        kf.Q = np.eye(4) * 0.1  # Process noise
        
        # Scale covariance by area (larger objects have more uncertainty)
        if area > 0:
            scale = np.sqrt(area) / 100.0
            kf.P[:2, :2] *= scale
            kf.R *= scale
        
        return kf
    
    def _initiate_track(self, detection: np.ndarray, frame_id: int) -> Track:
        """
        Initialize a new track from a detection.
        
        Args:
            detection: Detection array [x1, y1, x2, y2, score]
            frame_id: Current frame ID
            
        Returns:
            New Track object
        """
        bbox = detection[:4].astype(np.float32)
        score = float(detection[4])
        
        track_id = self.track_id_counter
        self.track_id_counter += 1
        
        kalman = self._create_kalman_filter(bbox)
        
        track = Track(
            track_id=track_id,
            kalman=kalman,
            bbox=bbox,
            score=score,
            frame_id=frame_id,
            state='tentative',
            age=1,
            hits=1,
            time_since_update=0
        )
        
        # Update ID mapping
        self.track_id_map[track_id] = track
        
        return track
    
    def _predict(self, track: Track) -> np.ndarray:
        """
        Predict next state using Kalman Filter.
        
        Args:
            track: Track object
            
        Returns:
            Predicted bbox [x1, y1, x2, y2]
        """
        track.kalman.predict()
        
        # Get predicted center
        state = track.kalman.x
        center_x, center_y = state[0], state[1]
        
        # OPTIMIZATION: Use fewer history frames for size estimation (faster)
        # Estimate bbox size from history (use average of last 3 frames instead of 5)
        if len(track.history) > 0:
            recent_bboxes = track.history[-3:] if len(track.history) >= 3 else track.history
            widths = [bbox[2] - bbox[0] for bbox in recent_bboxes]
            heights = [bbox[3] - bbox[1] for bbox in recent_bboxes]
            avg_width = np.mean(widths)
            avg_height = np.mean(heights)
        else:
            # Fallback to current bbox size
            avg_width = track.bbox[2] - track.bbox[0]
            avg_height = track.bbox[3] - track.bbox[1]
        
        # Construct predicted bbox
        predicted_bbox = np.array([
            center_x - avg_width / 2,
            center_y - avg_height / 2,
            center_x + avg_width / 2,
            center_y + avg_height / 2
        ], dtype=np.float32)
        
        return predicted_bbox
    
    def _update_track(self, track: Track, detection: np.ndarray) -> None:
        """
        Update track with new detection.
        
        Args:
            track: Track object to update
            detection: Detection array [x1, y1, x2, y2, score]
        """
        bbox = detection[:4].astype(np.float32)
        score = float(detection[4])
        
        # Calculate center for Kalman update
        center_x = (bbox[0] + bbox[2]) / 2.0
        center_y = (bbox[1] + bbox[3]) / 2.0
        measurement = np.array([center_x, center_y], dtype=np.float32)
        
        # Update Kalman Filter
        track.kalman.update(measurement)
        
        # Update track properties
        track.bbox = bbox
        track.score = score
        track.frame_id = self.frame_count
        track.hits += 1
        track.time_since_update = 0
        track.age += 1
        
        # Add to history
        # OPTIMIZATION: Reduced history from 30 to 10 frames to save memory and computation
        track.history.append(bbox.copy())
        if len(track.history) > 10:  # Limit history size (reduced from 30)
            track.history = track.history[-10:]
        
        # Update state: tentative -> confirmed after min_hits
        if track.state == 'tentative' and track.hits >= self.min_hits:
            track.state = 'confirmed'
    
    def _iou(self, bbox1: np.ndarray, bbox2: np.ndarray) -> float:
        """
        Calculate Intersection over Union (IoU) between two bboxes.
        
        Args:
            bbox1: Bounding box [x1, y1, x2, y2]
            bbox2: Bounding box [x1, y1, x2, y2]
            
        Returns:
            IoU value (0.0 to 1.0)
        """
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        if union <= 0:
            return 0.0
        
        return intersection / union
    
    def _gated_metric(
        self,
        tracks: List[Track],
        detections: np.ndarray
    ) -> np.ndarray:
        """
        Compute gated metric (IoU) between tracks and detections.
        
        OC-SORT uses observation-centric association, so we compute IoU
        between predicted track states and detections.
        
        Args:
            tracks: List of Track objects
            detections: Detection array (N, 5) [x1, y1, x2, y2, score]
            
        Returns:
            Cost matrix (M, N) where M=len(tracks), N=len(detections)
            Higher values = better match (IoU)
        """
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)
        
        cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
        
        for i, track in enumerate(tracks):
            # Predict track state
            predicted_bbox = self._predict(track)
            
            for j, detection in enumerate(detections):
                detection_bbox = detection[:4]
                # Compute IoU (higher is better, so we use 1 - IoU for cost)
                iou = self._iou(predicted_bbox, detection_bbox)
                cost_matrix[i, j] = 1.0 - iou  # Convert to cost (lower is better)
        
        return cost_matrix
    
    def _check_ambiguous_matching(
        self,
        cost_matrix: np.ndarray,
        matched_indices: List[Tuple[int, int]]
    ) -> bool:
        """
        Check if matching is ambiguous (multiple similar costs).
        
        Args:
            cost_matrix: Cost matrix from association
            matched_indices: List of (track_idx, det_idx) matches
            
        Returns:
            True if matching is ambiguous (second-best match close to best)
        """
        if len(matched_indices) < 2:
            return False
        
        # For each matched detection, check if other tracks have similar costs
        for track_idx, det_idx in matched_indices:
            if det_idx >= cost_matrix.shape[1]:
                continue
            
            # Get cost for this match
            best_cost = cost_matrix[track_idx, det_idx]
            
            # Find second-best cost for this detection
            costs_for_detection = cost_matrix[:, det_idx].copy()
            costs_for_detection[track_idx] = np.inf  # Exclude current match
            
            if len(costs_for_detection) > 0:
                second_best_cost = np.min(costs_for_detection)
                
                # If second-best is within 20% of best, it's ambiguous
                if second_best_cost < np.inf and abs(second_best_cost - best_cost) < 0.2:
                    return True
        
        return False
    
    def _check_kalman_uncertainty(self, track: Track) -> bool:
        """
        Check if Kalman filter has high prediction uncertainty.
        
        Args:
            track: Track object
            
        Returns:
            True if uncertainty exceeds threshold
        """
        # Check trace of position covariance matrix (position uncertainty)
        uncertainty = np.trace(track.kalman.P[:2, :2])
        return uncertainty > self.uncertainty_threshold
    
    def detect_confusion(
        self,
        track: Track,
        matched_detection: Optional[np.ndarray],
        cost_matrix: np.ndarray,
        matched_indices: List[Tuple[int, int]]
    ) -> Dict[str, bool]:
        """
        Detect if tracker is confused and needs semantic validation.
        
        Returns dict with confusion indicators:
        - low_confidence: IoU near threshold (ambiguous match)
        - ambiguous_match: Multiple similar detections
        - id_switch: Track ID changed recently (track was unmatched then matched)
        - high_uncertainty: High Kalman filter uncertainty
        
        Args:
            track: Track object
            matched_detection: Matched detection array [x1, y1, x2, y2, score] or None
            cost_matrix: Cost matrix from association
            matched_indices: List of (track_idx, det_idx) matches
            
        Returns:
            Dict with confusion indicators (True if detected)
        """
        confusion = {
            "low_confidence": False,
            "ambiguous_match": False,
            "id_switch": False,
            "high_uncertainty": False
        }
        
        # Check low confidence (IoU near threshold - ambiguous match)
        if matched_detection is not None:
            predicted_bbox = self._predict(track)
            iou = self._iou(predicted_bbox, matched_detection[:4])
            # IoU is near threshold (within 20% range) - ambiguous
            confusion["low_confidence"] = (
                iou < self.iou_threshold * 1.2 and 
                iou > self.iou_threshold * 0.8
            )
        
        # Check ambiguous match (multiple similar costs)
        if len(matched_indices) > 1:
            confusion["ambiguous_match"] = self._check_ambiguous_matching(cost_matrix, matched_indices)
        
        # Check ID switch (track was unmatched then matched - indicates potential confusion)
        # This happens when track.time_since_update > 0 and then gets matched
        confusion["id_switch"] = track.time_since_update > 0 and track.time_since_update < 3
        
        # Check high uncertainty (Kalman filter covariance)
        confusion["high_uncertainty"] = self._check_kalman_uncertainty(track)
        
        return confusion
    
    def _associate_detections_to_tracks(
        self,
        tracks: List[Track],
        detections: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Associate detections to tracks using Linear Assignment Problem (LAP).
        
        OC-SORT observation-centric approach: use IoU between predicted states and detections.
        
        Args:
            tracks: List of Track objects
            detections: Detection array (N, 5) [x1, y1, x2, y2, score]
            
        Returns:
            Tuple of (matched_indices, unmatched_tracks, unmatched_detections)
            - matched_indices: Array of (track_idx, det_idx) pairs
            - unmatched_tracks: List of track indices not matched
            - unmatched_detections: List of detection indices not matched
        """
        if len(tracks) == 0:
            return np.empty((0, 2), dtype=np.int32), [], list(range(len(detections)))
        
        if len(detections) == 0:
            return np.empty((0, 2), dtype=np.int32), list(range(len(tracks))), []
        
        # Compute cost matrix (IoU-based)
        cost_matrix = self._gated_metric(tracks, detections)
        
        # Apply IoU threshold: set high cost for low IoU matches
        cost_matrix[cost_matrix > (1.0 - self.iou_threshold)] = 1e5
        
        # Solve Linear Assignment Problem
        # lapjv returns (row_indices, col_indices, cost)
        # row_indices[i] = j means track i is matched to detection j
        # OPTIMIZATION: Handle non-square cost matrices (different number of tracks vs detections)
        try:
            # Check if cost matrix is square
            is_square = cost_matrix.shape[0] == cost_matrix.shape[1]
            if is_square:
                _, col_indices, _ = lapjv(cost_matrix)
            else:
                # Non-square matrix: use extend_cost=True to pad with high costs
                _, col_indices, _ = lapjv(cost_matrix, extend_cost=True)
            
            matched_indices = []
            unmatched_tracks = []
            unmatched_detections = []
            
            # Process matches
            for track_idx, det_idx in enumerate(col_indices):
                if det_idx < len(detections) and cost_matrix[track_idx, det_idx] < 1e5:
                    # Valid match
                    matched_indices.append([track_idx, det_idx])
                else:
                    # No match for this track
                    unmatched_tracks.append(track_idx)
            
            # Find unmatched detections
            matched_det_indices = set([idx[1] for idx in matched_indices])
            unmatched_detections = [i for i in range(len(detections)) if i not in matched_det_indices]
            
            return np.array(matched_indices, dtype=np.int32), unmatched_tracks, unmatched_detections
            
        except Exception as e:
            logger.error(f"LAP solving failed: {e}")
            # Fallback: no matches
            return np.empty((0, 2), dtype=np.int32), list(range(len(tracks))), list(range(len(detections)))
    
    def update(
        self,
        detections: np.ndarray,
        confusion_callback: Optional[Callable[[Dict[str, Any]], None]] = None
    ) -> Tuple[List[Track], List[Dict[str, Any]]]:
        """
        Update tracker with new detections.
        
        Args:
            detections: Detection array (N, 5) where columns are [x1, y1, x2, y2, score]
            confusion_callback: Optional callback to signal confusion events
            
        Returns:
            Tuple of (active_tracks, confusion_events)
            - active_tracks: List of Track objects (mutable, for semantic governance)
            - confusion_events: List of confusion event dicts per track
        """
        self.frame_count += 1
        
        # Filter detections by confidence threshold
        if len(detections) > 0:
            valid_mask = detections[:, 4] >= self.det_thresh
            detections = detections[valid_mask]
        
        # Separate confirmed and tentative tracks
        confirmed_tracks = [t for t in self.tracks if t.state == 'confirmed']
        tentative_tracks = [t for t in self.tracks if t.state == 'tentative']
        
        # Associate detections to confirmed tracks first
        matched, unmatched_confirmed, unmatched_detections = self._associate_detections_to_tracks(
            confirmed_tracks, detections
        )
        
        # Compute cost matrix for confusion detection
        cost_matrix = self._gated_metric(confirmed_tracks, detections) if len(confirmed_tracks) > 0 and len(detections) > 0 else np.array([])
        
        confusion_events = []
        
        # Update matched confirmed tracks and detect confusion
        matched_list = matched.tolist() if len(matched) > 0 else []
        for match in matched:
            track_idx, det_idx = int(match[0]), int(match[1])
            track = confirmed_tracks[track_idx]
            detection = detections[det_idx]
            
            # Detect confusion before updating
            confusion = self.detect_confusion(
                track,
                detection,
                cost_matrix,
                matched_list
            )
            
            # Signal confusion if detected
            if any(confusion.values()) and confusion_callback is not None:
                confusion_event = {
                    "track_id": track.track_id,
                    "confusion_types": [k for k, v in confusion.items() if v],
                    "frame_id": self.frame_count,
                    "bbox": detection[:4].tolist(),
                    "iou": self._iou(self._predict(track), detection[:4])
                }
                confusion_events.append(confusion_event)
                confusion_callback(confusion_event)
            
            # Update track
            self._update_track(track, detection)
        
        # Associate remaining detections to tentative tracks
        if len(unmatched_detections) > 0:
            remaining_detections = detections[unmatched_detections]
            matched_tent, unmatched_tentative, unmatched_detections = self._associate_detections_to_tracks(
                tentative_tracks, remaining_detections
            )
            
            # Compute cost matrix for tentative tracks
            tent_cost_matrix = self._gated_metric(tentative_tracks, remaining_detections) if len(tentative_tracks) > 0 and len(remaining_detections) > 0 else np.array([])
            
            # Update matched tentative tracks and detect confusion
            matched_tent_list = matched_tent.tolist() if len(matched_tent) > 0 else []
            for match in matched_tent:
                track_idx, det_idx = int(match[0]), int(match[1])
                track = tentative_tracks[track_idx]
                detection = remaining_detections[det_idx]
                
                # Detect confusion
                confusion = self.detect_confusion(
                    track,
                    detection,
                    tent_cost_matrix,
                    matched_tent_list
                )
                
                # Signal confusion if detected
                if any(confusion.values()) and confusion_callback is not None:
                    confusion_event = {
                        "track_id": track.track_id,
                        "confusion_types": [k for k, v in confusion.items() if v],
                        "frame_id": self.frame_count,
                        "bbox": detection[:4].tolist(),
                        "iou": self._iou(self._predict(track), detection[:4])
                    }
                    confusion_events.append(confusion_event)
                    confusion_callback(confusion_event)
                
                # Update track
                self._update_track(track, detection)
            
            # Remaining unmatched detections become new tentative tracks
            for det_idx in unmatched_detections:
                new_track = self._initiate_track(remaining_detections[det_idx], self.frame_count)
                self.tracks.append(new_track)
        else:
            unmatched_tentative = list(range(len(tentative_tracks)))
        
        # Update unmatched tracks
        all_unmatched_track_indices = []
        
        # Unmatched confirmed tracks
        for track_idx in unmatched_confirmed:
            track = confirmed_tracks[track_idx]
            track.time_since_update += 1
            all_unmatched_track_indices.append(self.tracks.index(track))
        
        # Unmatched tentative tracks
        for track_idx in unmatched_tentative:
            track = tentative_tracks[track_idx]
            track.time_since_update += 1
            all_unmatched_track_indices.append(self.tracks.index(track))
        
        # Remove old tracks
        tracks_to_remove = []
        for i, track in enumerate(self.tracks):
            if track.time_since_update > self.max_age:
                tracks_to_remove.append(i)
                # Remove from ID mapping
                if track.track_id in self.track_id_map:
                    del self.track_id_map[track.track_id]
                track.state = 'deleted'
        
        # Remove in reverse order to maintain indices
        for i in reversed(tracks_to_remove):
            del self.tracks[i]
        
        # Return active tracks (confirmed and tentative, not deleted)
        active_tracks = [t for t in self.tracks if t.state != 'deleted']
        return active_tracks, confusion_events
    
    def force_id_switch(self, track_id: int, new_id: int) -> bool:
        """
        Force an identity switch for semantic governance.
        
        Allows Semantic Governor to manually override track identity
        when semantic constraint violations are detected.
        
        Args:
            track_id: Current track ID to switch
            new_id: New track ID to assign
            
        Returns:
            True if switch successful, False if track_id not found
        """
        # Find track with track_id
        if track_id not in self.track_id_map:
            logger.warning(f"Track ID {track_id} not found for force_id_switch")
            return False
        
        track = self.track_id_map[track_id]
        
        # Check if new_id already exists
        if new_id in self.track_id_map and new_id != track_id:
            # Handle collision: reassign old track to next available ID
            old_track = self.track_id_map[new_id]
            # Find next available ID
            while self.track_id_counter in self.track_id_map:
                self.track_id_counter += 1
            old_track.track_id = self.track_id_counter
            self.track_id_map[self.track_id_counter] = old_track
            del self.track_id_map[new_id]
            logger.info(f"ID collision: reassigned track {new_id} to {self.track_id_counter}")
        
        # Update track ID
        old_id = track.track_id
        track.track_id = new_id
        
        # Update ID mapping
        del self.track_id_map[old_id]
        self.track_id_map[new_id] = track
        
        logger.info(f"Force ID switch: Track {old_id} -> {new_id}")
        return True

