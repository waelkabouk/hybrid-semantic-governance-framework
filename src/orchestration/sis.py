"""Semantic Identity State (SIS) structure and Semantic Consistency Score (SCS) function.

This module implements the formal SIS structure as defined in the methodology:
SIS_i = {A_rigid, A_transient, H_history}
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
import json


@dataclass
class RigidAttributes:
    """A_rigid: Attributes invariant to short-term change (e.g., Silver, Sedan)."""
    color: str = ""
    vehicle_type: str = ""  # car, truck, sedan, etc.
    distinctive_marks: List[str] = field(default_factory=list)  # Permanent marks like roof rack, stickers
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "color": self.color,
            "vehicle_type": self.vehicle_type,
            "distinctive_marks": self.distinctive_marks
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RigidAttributes":
        """Create from dictionary."""
        return cls(
            color=data.get("color", ""),
            vehicle_type=data.get("vehicle_type", ""),
            distinctive_marks=data.get("distinctive_marks", [])
        )
    
    @classmethod
    def from_vlm_attributes(cls, vlm_attrs: Dict[str, Any]) -> "RigidAttributes":
        """Extract rigid attributes from VLM output.
        
        Matches methodology: S_vec = {Color, Class, Marks}
        """
        # Support both "class" (methodology) and "type" (legacy) for backward compatibility
        vehicle_class = vlm_attrs.get("class", "") or vlm_attrs.get("type", "")
        return cls(
            color=vlm_attrs.get("color", "").strip().lower(),
            vehicle_type=vehicle_class.strip().lower(),
            distinctive_marks=vlm_attrs.get("distinctive_marks", [])
        )


@dataclass
class TransientAttributes:
    """A_transient: Attributes allowed to change (e.g., Brake lights on)."""
    brake_lights: bool = False
    turn_signal: Optional[str] = None  # "left", "right", None
    speed_category: Optional[str] = None  # "stationary", "slow", "fast"
    other_transient: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "brake_lights": self.brake_lights,
            "turn_signal": self.turn_signal,
            "speed_category": self.speed_category,
            "other_transient": self.other_transient
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TransientAttributes":
        """Create from dictionary."""
        return cls(
            brake_lights=data.get("brake_lights", False),
            turn_signal=data.get("turn_signal"),
            speed_category=data.get("speed_category"),
            other_transient=data.get("other_transient", {})
        )


@dataclass
class HistoryEntry:
    """Single entry in the history of observations."""
    timestamp: str
    cam_id: str
    track_id: int
    attributes: Dict[str, Any]
    vector_distance: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "timestamp": self.timestamp,
            "cam_id": self.cam_id,
            "track_id": self.track_id,
            "attributes": self.attributes,
            "vector_distance": self.vector_distance
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HistoryEntry":
        """Create from dictionary."""
        return cls(
            timestamp=data.get("timestamp", ""),
            cam_id=data.get("cam_id", ""),
            track_id=data.get("track_id", 0),
            attributes=data.get("attributes", {}),
            vector_distance=data.get("vector_distance")
        )


@dataclass
class SemanticIdentityState:
    """SIS_i = {A_rigid, A_transient, H_history}
    
    Complete Semantic Identity State as defined in the methodology.
    """
    rigid: RigidAttributes = field(default_factory=RigidAttributes)
    transient: TransientAttributes = field(default_factory=TransientAttributes)
    history: List[HistoryEntry] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "A_rigid": self.rigid.to_dict(),
            "A_transient": self.transient.to_dict(),
            "H_history": [entry.to_dict() for entry in self.history]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticIdentityState":
        """Create from dictionary."""
        rigid_data = data.get("A_rigid", {})
        transient_data = data.get("A_transient", {})
        history_data = data.get("H_history", [])
        
        return cls(
            rigid=RigidAttributes.from_dict(rigid_data),
            transient=TransientAttributes.from_dict(transient_data),
            history=[HistoryEntry.from_dict(entry) for entry in history_data]
        )
    
    @classmethod
    def from_legacy_metadata(cls, metadata: Dict[str, Any]) -> "SemanticIdentityState":
        """Convert from legacy flat metadata format to hierarchical SIS structure."""
        rigid = RigidAttributes.from_vlm_attributes(metadata)
        transient = TransientAttributes()  # Empty transient attributes
        history = []  # Empty history
        
        return cls(rigid=rigid, transient=transient, history=history)
    
    def add_history_entry(
        self,
        cam_id: str,
        track_id: int,
        attributes: Dict[str, Any],
        vector_distance: Optional[float] = None
    ) -> None:
        """Add a new entry to the history."""
        entry = HistoryEntry(
            timestamp=datetime.now().isoformat(),
            cam_id=cam_id,
            track_id=track_id,
            attributes=attributes,
            vector_distance=vector_distance
        )
        self.history.append(entry)
        
        # Limit history size to last 100 entries
        if len(self.history) > 100:
            self.history = self.history[-100:]
    
    def update_from_vlm(self, vlm_attrs: Dict[str, Any]) -> None:
        """Update rigid attributes from VLM output."""
        new_rigid = RigidAttributes.from_vlm_attributes(vlm_attrs)
        # Only update if new attributes are non-empty
        if new_rigid.color:
            self.rigid.color = new_rigid.color
        if new_rigid.vehicle_type:
            self.rigid.vehicle_type = new_rigid.vehicle_type
        if new_rigid.distinctive_marks:
            # Merge distinctive marks (avoid duplicates)
            existing_marks = set(self.rigid.distinctive_marks)
            for mark in new_rigid.distinctive_marks:
                if mark not in existing_marks:
                    self.rigid.distinctive_marks.append(mark)


def compute_semantic_consistency_score(
    sis_old: SemanticIdentityState,
    sis_new: SemanticIdentityState
) -> bool:
    """
    Compute Semantic Consistency Score (SCS) as defined in methodology.
    
    This is the binary governance function C(SIS_i, SIS_j) that returns:
    - True (1): Semantic consistency maintained, association allowed
    - False (0): Semantic inconsistency detected, association vetoed
    
    Args:
        sis_old: Historical SIS from memory (T_old)
        sis_new: New SIS from current observation (T_new)
        
    Returns:
        True if semantically consistent (CONFIRM), False if inconsistent (VETO)
    """
    # Extract rigid attributes for comparison
    old_rigid = sis_old.rigid
    new_rigid = sis_new.rigid
    
    # Rule 1: Color mismatch (if both are non-empty)
    if old_rigid.color and new_rigid.color:
        if old_rigid.color.lower().strip() != new_rigid.color.lower().strip():
            return False  # VETO: Color mismatch
    
    # Rule 2: Vehicle type mismatch (if both are non-empty)
    if old_rigid.vehicle_type and new_rigid.vehicle_type:
        old_type = old_rigid.vehicle_type.lower().strip()
        new_type = new_rigid.vehicle_type.lower().strip()
        
        # Normalize vehicle types for comparison
        type_normalizations = {
            "sedan": "car",
            "coupe": "car",
            "hatchback": "car",
            "wagon": "car",
            "pickup": "truck",
            "pick-up": "truck"
        }
        
        old_type_norm = type_normalizations.get(old_type, old_type)
        new_type_norm = type_normalizations.get(new_type, new_type)
        
        if old_type_norm != new_type_norm:
            return False  # VETO: Type mismatch (e.g., Sedan != Truck)
    
    # Rule 3: Distinctive marks contradiction
    # If old has permanent marks that new doesn't have, and new has different permanent marks
    # This is a soft check - we allow new marks to be added, but not contradictory ones
    if old_rigid.distinctive_marks and new_rigid.distinctive_marks:
        old_marks_set = set(m.lower() for m in old_rigid.distinctive_marks)
        new_marks_set = set(m.lower() for m in new_rigid.distinctive_marks)
        
        # If there's significant overlap, allow (same vehicle with updated marks)
        # If completely different, might be different vehicle
        # For now, we're lenient - only veto if type/color mismatch
        # This could be made stricter if needed
    
    # If all checks pass, return True (CONFIRM)
    return True

