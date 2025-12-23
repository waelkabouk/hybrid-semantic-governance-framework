"""
Utility functions for converting between Track objects and Detections format.

Maintains compatibility with supervision library while using OC-SORT internally.
"""

from typing import List, Optional
import numpy as np
from supervision import Detections

from src.core.trackers.ocsort import Track


def tracks_to_detections(tracks: List[Track], class_id: Optional[int] = None) -> Detections:
    """
    Convert list of Track objects to supervision Detections format.
    
    Args:
        tracks: List of Track objects from OCSort
        class_id: Optional default class_id to assign to all tracks (e.g., 2 for car)
        
    Returns:
        Detections object compatible with supervision library
    """
    if len(tracks) == 0:
        return Detections.empty()
    
    # Extract bboxes, track IDs, and scores
    xyxy = []
    tracker_ids = []
    confidences = []
    class_ids = []
    
    for track in tracks:
        # Skip deleted tracks
        if track.state == 'deleted':
            continue
        
        xyxy.append(track.bbox)
        tracker_ids.append(track.track_id)
        confidences.append(track.score)
        # Use provided class_id or default to 2 (car) if None
        class_ids.append(class_id if class_id is not None else 2)
    
    if len(xyxy) == 0:
        return Detections.empty()
    
    # Convert to numpy arrays
    xyxy_array = np.array(xyxy, dtype=np.float32)
    tracker_id_array = np.array(tracker_ids, dtype=np.int32)
    confidence_array = np.array(confidences, dtype=np.float32)
    class_id_array = np.array(class_ids, dtype=np.int32)
    
    return Detections(
        xyxy=xyxy_array,
        tracker_id=tracker_id_array,
        confidence=confidence_array,
        class_id=class_id_array
    )


def detections_to_ocsort_format(detections: Detections) -> np.ndarray:
    """
    Convert supervision Detections to OC-SORT format.
    
    Args:
        detections: Detections object from supervision library
        
    Returns:
        Detection array (N, 5) with columns [x1, y1, x2, y2, score]
    """
    if len(detections) == 0:
        return np.empty((0, 5), dtype=np.float32)
    
    # Extract bboxes
    xyxy = detections.xyxy
    
    # Extract scores (use confidence if available, otherwise default to 1.0)
    if detections.confidence is not None:
        scores = detections.confidence
    else:
        scores = np.ones(len(detections), dtype=np.float32)
    
    # Combine into OC-SORT format: (N, 5) [x1, y1, x2, y2, score]
    ocsort_detections = np.column_stack([xyxy, scores]).astype(np.float32)
    
    return ocsort_detections

