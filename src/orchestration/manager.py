"""Async Orchestrator for Vehicle Identity State (VIS) with Semantic Veto Logic.

Implements the Hybrid Semantic-Governance Framework (HSGF) as defined in the methodology.
Uses formal Semantic Consistency Score (SCS) for probationary identity governance.
"""

import asyncio
import uuid
import logging
import os
from typing import Dict, List, Optional, Any, TypedDict, Tuple
from enum import Enum
import numpy as np

from src.local_vlm.florence import LocalVehicleGovernor
from src.memory.storage import VehicleMemory
from src.orchestration.sis import (
    SemanticIdentityState,
    RigidAttributes,
    compute_semantic_consistency_score
)
from src.utils.config import load_config, get_config_value

logger = logging.getLogger(__name__)


class VetoResult(Enum):
    """Veto protocol result codes."""
    VETO_ID_SWITCH = "VETO_ID_SWITCH"
    CONFIRM_MATCH = "CONFIRM_MATCH"


class Tracklet(TypedDict, total=False):
    """
    Candidate Tracklet (τ_cand) structure from Visual Engine.
    
    As per methodology: Candidate Tracklets are tentative and subject to SIS validation.
    These are produced by the Fast Path (High-Frequency Visual State Estimation)
    and must pass through the Semantic Governance layer before being confirmed.
    """
    track_id: int
    frames: List[np.ndarray]  # Cropped vehicle images from original frames
    vector: np.ndarray  # 768-dimensional embedding
    bbox: Optional[Dict[str, float]]  # Optional bounding box info
    cam_id: str  # Camera identifier for logging
    is_tentative: bool = True  # Mark as tentative (candidate) until SIS validation


class AsyncOrchestrator:
    """
    Global Identity Governance - Phase 3 of HSGF.
    
    Implements the Semantic Governance mechanism that distinguishes this work from 
    prior fusion-based approaches. This orchestrator manages the Veto Protocol using
    formal Semantic Consistency Score (SCS) computation.
    
    Implements constrained optimization:
    argmax P(Visual|T) subject to C(SIS_i, SIS_j) = 1
    
    Where C is the binary governance function that returns 0 (Reject) if SIS contradicts.
    """
    
    def __init__(
        self,
        gemini_api_key: Optional[str] = None,  # Kept for backward compatibility, ignored
        memory_uri: str = "./data/lancedb",
        config_path: str = "config.yaml"
    ) -> None:
        """
        Initialize AsyncOrchestrator.
        
        Args:
            gemini_api_key: Deprecated parameter (kept for backward compatibility, ignored).
            memory_uri: Path to LanceDB database directory.
            config_path: Path to configuration YAML file.
        """
        # Load matching configuration
        try:
            config = load_config(config_path)
            matching_config = config.get("matching", {})
            self.vector_top_k = matching_config.get("vector_top_k", 5)
            self.vector_max_distance = matching_config.get("vector_max_distance", 0.5)
            self.semantic_fallback = matching_config.get("semantic_fallback", True)
            self.semantic_limit = matching_config.get("semantic_limit", 10)
        except Exception as e:
            logger.warning(f"Failed to load matching config, using defaults: {e}")
            self.vector_top_k = 5
            self.vector_max_distance = 0.5
            self.semantic_fallback = True
            self.semantic_limit = 10
        
        # Initialize LocalVehicleGovernor (local Florence-2 model) with graceful degradation
        self.governor = None
        self.governor_available = False
        try:
            self.governor = LocalVehicleGovernor()
            self.governor_available = getattr(self.governor, 'available', False)
            if not self.governor_available:
                logger.warning("[ORCHESTRATOR] Florence-2 model unavailable, falling back to vector-only matching")
        except Exception as e:
            logger.warning(f"[ORCHESTRATOR] LocalVehicleGovernor initialization failed: {e}")
            logger.warning("[ORCHESTRATOR] Continuing with vector-only matching (graceful degradation)")
            self.governor_available = False
        
        # Initialize Global Identity Registry (LanceDB)
        # The Global Identity Registry stores persistent SIS for all vehicles across the network.
        # New tracklets are denied entry until they pass semantic validation (Probationary Entry Mechanism).
        try:
            self.memory = VehicleMemory(uri=memory_uri)
        except Exception as e:
            logger.error(f"Global Identity Registry (VehicleMemory) initialization failed: {e}")
            raise
        
        # Track stability: track_id -> frame_count
        self.track_stability: Dict[int, int] = {}
        
        # Track frames cache: track_id -> frames list
        self.track_frames: Dict[int, List[np.ndarray]] = {}
        
        # Track-to-global_id mapping: track_id -> global_id
        self.track_to_global_id: Dict[Tuple[str, int], str] = {}  # (cam_id, track_id) -> global_id
        
        # Track validation attempts: (cam_id, track_id) -> attempt_count
        # Used to prevent infinite retry loops
        self.track_validation_attempts: Dict[Tuple[str, int], int] = {}
        self.max_validation_attempts: int = 3  # Max retries per track
        
        # Association validation: track_id -> validation status
        # Tracks are tentative until semantically validated
        self.track_validated: Dict[Tuple[str, int], bool] = {}  # (cam_id, track_id) -> bool
        
        # Track association history: track_id -> last seen embedding
        # Used to detect when OC-SORT proposes a new association
        self.track_last_embedding: Dict[Tuple[str, int], np.ndarray] = {}  # (cam_id, track_id) -> embedding
        
        # Track embedding count: track_id -> number of embeddings seen
        # Used to check if we have enough data for association validation
        self.track_embedding_count: Dict[Tuple[str, int], int] = {}  # (cam_id, track_id) -> count
        
        # Stability threshold (frames required before triggering analysis)
        self.stability_threshold: int = 10
        
        # Event-triggered tracks: track_id -> confusion event info
        self.confusion_triggered_tracks: Dict[int, Dict[str, Any]] = {}  # track_id -> confusion event
        
        # Veto information with SIS details for SVSR tracking
        self.veto_sis_info: Dict[Tuple[str, int], Tuple[SemanticIdentityState, SemanticIdentityState]] = {}  # (cam_id, track_id) -> (old_sis, new_sis)
        
        # Backpressure: Limit concurrent SIS validations to prevent memory exhaustion
        self.validation_semaphore = asyncio.Semaphore(5)  # Max 5 concurrent validations
        
        # Locks for thread-safe operations
        self.track_lock = asyncio.Lock()  # Lock for track state modifications
    
    def _format_vehicle_description(self, attributes: Dict[str, Any]) -> str:
        """
        Format vehicle attributes into a human-readable description.
        
        Args:
            attributes: Dictionary with vehicle attributes (color, class/type, etc.)
            
        Returns:
            Formatted string like "Silver Sedan" or "Red Truck"
        """
        color = attributes.get("color", "").strip()
        # Support both "class" (methodology) and "type" (legacy)
        vehicle_class = attributes.get("class", "") or attributes.get("type", "")
        vehicle_class = vehicle_class.strip()
        
        parts = []
        if color:
            parts.append(color.capitalize())
        if vehicle_class:
            parts.append(vehicle_class.capitalize())
        
        if not parts:
            return "Unknown Vehicle"
        
        return " ".join(parts)
    
    async def validate_association(
        self,
        cam_id: str,
        track_id: int,
        embedding: np.ndarray,
        frame_crop: np.ndarray
    ) -> Optional[VetoResult]:
        """
        Validate a proposed association for already-validated tracks.
        
        This is a lightweight check for tracks that have already passed full SIS validation.
        For unvalidated tracks, we defer to full SIS validation when the track becomes stable.
        
        Args:
            cam_id: Camera identifier
            track_id: Track ID proposed by OC-SORT
            embedding: Visual embedding of the new detection
            frame_crop: Cropped vehicle image for semantic analysis (unused, kept for API compatibility)
            
        Returns:
            VetoResult.CONFIRM_MATCH if association is consistent, None to defer to full validation
        """
        track_key = (cam_id, track_id)
        
        # Update association tracking
        async with self.track_lock:
            # If this is a new track, mark as tentative
            if track_key not in self.track_last_embedding:
                self.track_validated[track_key] = False
                return None  # Defer to full validation when stable
            
            # Update tracking
            self.track_last_embedding[track_key] = embedding
            self.track_embedding_count[track_key] = self.track_embedding_count.get(track_key, 0) + 1
            
            # Only validate if track is already validated
            if self.track_validated.get(track_key, False):
                # Check if association is consistent with existing global_id
                global_id = self.track_to_global_id.get(track_key)
                if global_id:
                    memory_match = self.memory.search_by_vector(embedding, limit=1)
                    if memory_match and memory_match["global_id"] == global_id:
                        return VetoResult.CONFIRM_MATCH
            
            # Defer to full SIS validation for unvalidated tracks
            return None
    
    def is_track_validated(self, cam_id: str, track_id: int) -> bool:
        """
        Check if a track has been semantically validated.
        
        Methodology: Tracks are tentative until SIS validation.
        
        Args:
            cam_id: Camera identifier
            track_id: Track ID
            
        Returns:
            True if track is validated, False if still tentative
        """
        track_key = (cam_id, track_id)
        return self.track_validated.get(track_key, False)
    
    async def handle_confusion_event(
        self,
        cam_id: str,
        track_id: int,
        confusion_event: Dict[str, Any],
        track_frames: List[np.ndarray],
        track_vector: np.ndarray
    ) -> Optional[VetoResult]:
        """
        Handle confusion event by triggering SIS extraction.
        
        This implements event-triggered Slow Path as per methodology.
        The Slow Path is triggered when the tracker is confused, not just on stability.
        
        Args:
            cam_id: Camera identifier
            track_id: Track ID that triggered confusion
            confusion_event: Confusion event dict with confusion_types, frame_id, bbox
            track_frames: List of frame crops for this track
            track_vector: Visual embedding vector for this track
            
        Returns:
            VetoResult if processed, None if not enough data
        """
        # Store confusion event
        self.confusion_triggered_tracks[track_id] = {
            "cam_id": cam_id,
            "confusion_types": confusion_event.get("confusion_types", []),
            "frame_id": confusion_event.get("frame_id", 0),
            "bbox": confusion_event.get("bbox", [])
        }
        
        logger.info(f"[EVENT]    Confusion detected for Track #{track_id} ({cam_id}): {confusion_event.get('confusion_types', [])}")
        logger.info(f"[EVENT]    Triggering Slow Path (SIS extraction)...")
        
        # Trigger SIS extraction (Slow Path) - use same processing as stable tracks
        return await self._process_track_with_sis(
            track_id=track_id,
            vector=track_vector,
            frames=track_frames,
            cam_id=cam_id,
            trigger_reason="confusion_event"
        )
    
    async def ingest_tracklet(self, tracklet: Tracklet) -> Optional[VetoResult]:
        """
        Ingest tracklet from Visual Engine and process if stable and not yet verified.
        
        Supports both stability threshold (baseline) and event-triggered (confusion) processing.
        
        Args:
            tracklet: Tracklet dictionary with track_id, frames, vector, and optional bbox.
            
        Returns:
            VetoResult if track is processed, None otherwise.
        """
        track_id = tracklet["track_id"]
        frames = tracklet["frames"]
        vector = tracklet["vector"]
        cam_id = tracklet.get("cam_id", "Unknown")
        
        # Check if track was triggered by confusion event (event-triggered Slow Path)
        if track_id in self.confusion_triggered_tracks:
            # Process immediately (event-triggered)
            logger.info(f"[EVENT]    Processing Track #{track_id} ({cam_id}) - Event-triggered (confusion detected)")
            # Remove from confusion triggered (processed)
            confusion_info = self.confusion_triggered_tracks.pop(track_id)
            return await self._process_track_with_sis(
                track_id=track_id,
                vector=vector,
                frames=frames,
                cam_id=cam_id,
                trigger_reason="confusion_event"
            )
        
        # Otherwise, use stability threshold (baseline trigger)
        # Update track stability counter
        if track_id not in self.track_stability:
            self.track_stability[track_id] = 0
            self.track_frames[track_id] = []
        
        # Accumulate frames for this track
        self.track_frames[track_id].extend(frames)
        self.track_stability[track_id] += len(frames)
        
        # Check if track is stable (>10 frames) AND not yet validated (allows retry if failed)
        track_key = (cam_id, track_id)
        validation_attempts = self.track_validation_attempts.get(track_key, 0)
        
        if (self.track_stability[track_id] > self.stability_threshold and 
            not self.track_validated.get(track_key, False) and
            validation_attempts < self.max_validation_attempts):
            # Increment attempt counter
            self.track_validation_attempts[track_key] = validation_attempts + 1
            # Log event
            logger.info(f"[EVENT]    Track #{track_id} ({cam_id}) is Stable (>10 frames). Triggering Governor... (Attempt {validation_attempts + 1}/{self.max_validation_attempts})")
            # Mark as processed (False = in progress, will be updated after validation)
            self.track_validated[track_key] = False
            # Trigger SIS extraction (baseline trigger)
            return await self._process_track_with_sis(
                track_id=track_id,
                vector=vector,
                frames=self.track_frames[track_id],
                cam_id=cam_id,
                trigger_reason="stability"
            )
        elif validation_attempts >= self.max_validation_attempts:
            logger.warning(f"[VALIDATION] Track #{track_id} ({cam_id}) exceeded max validation attempts ({self.max_validation_attempts}). Giving up.")
        
        return None
    
    async def _process_track_with_sis(
        self,
        track_id: int,
        vector: np.ndarray,
        frames: List[np.ndarray],
        cam_id: str,
        trigger_reason: str = "stability"
    ) -> VetoResult:
        """
        Process stable track through VETO protocol using formal SCS function.
        
        Implements the constrained optimization formulation from methodology Section 3.2:
        argmax P(Visual|T) subject to C(SIS_i, SIS_j) = 1
        
        Algorithm:
        1. Find top-k visual candidates (argmax P(Visual|T) for k candidates)
        2. Filter by hard constraint C(SIS_i, SIS_j) = 1 (binary check)
        3. Select best visual match from valid candidates
        4. If no valid candidates, try semantic-only fallback
        
        Args:
            track_id: Track identifier.
            vector: 768-dimensional embedding vector.
            frames: List of frame crops for VLM analysis.
            cam_id: Camera identifier.
            trigger_reason: Reason for triggering SIS extraction (e.g., "stability", "confusion_event").
            
        Returns:
            VetoResult indicating VETO_ID_SWITCH or CONFIRM_MATCH.
        """
        # FIX: Use backpressure semaphore to limit concurrent SIS validations
        async with self.validation_semaphore:
            # Get accumulated frames for this track
            frames = self.track_frames.get(track_id, [])
            
            if not frames:
                # No frames available, cannot process
                return VetoResult.CONFIRM_MATCH
            
            # Trigger LocalVehicleGovernor (may return empty if model unavailable)
            # FIX: Graceful degradation - use vector-only matching if VLM unavailable
            if self.governor_available and self.governor:
                try:
                    vlm_attributes = await self.governor.analyze_clip(frames)
                except Exception as e:
                    logger.warning(f"VLM analysis failed for track {track_id}, falling back to vector-only: {e}")
                    vlm_attributes = {}
            else:
                # Graceful degradation: vector-only matching
                vlm_attributes = {}
        
        # Create new SIS from current observation
        new_sis = SemanticIdentityState.from_legacy_metadata(vlm_attributes)
        
        # CONSTRAINED OPTIMIZATION: argmax P(Visual|T) subject to C(SIS_i, SIS_j) = 1
        # Step 1: Find top-k visual candidates (argmax P(Visual|T) for k candidates)
        logger.info(f"[LOGIC]    Computing P(Visual|T) for Track #{track_id} (top-{self.vector_top_k} candidates)...")
        candidates_result = self.memory.search_by_vector(
            vector, 
            top_k=self.vector_top_k, 
            max_distance=self.vector_max_distance
        )
        
        # Normalize candidates to list format
        if candidates_result is None:
            candidates = []
        elif isinstance(candidates_result, dict):
            # Single result (backward compatibility)
            candidates = [candidates_result]
        else:
            # List of candidates
            candidates = candidates_result
        
        logger.info(f"[LOGIC]    Found {len(candidates)} vector candidate(s) within distance threshold.")
        
        # Step 2: Filter by hard constraint C(SIS_i, SIS_j) = 1
        valid_candidates = []
        for candidate in candidates:
            old_sis = candidate.get("sis")
            if old_sis is None:
                # Legacy format - convert to SIS
                old_sis = SemanticIdentityState.from_legacy_metadata(candidate.get("metadata", {}))
            
            # Compute Semantic Consistency Score (SCS) - binary governance function
            if self.governor_available and vlm_attributes:
                # We have semantic attributes - apply hard constraint
                scs_result = compute_semantic_consistency_score(old_sis, new_sis)
            else:
                # Vector-only mode: skip semantic constraint (no semantic attributes available)
                scs_result = True
            
            if scs_result:  # C(SIS_i, SIS_j) = 1 (TRUE) - constraint satisfied
                valid_candidates.append(candidate)
                logger.debug(f"[LOGIC]    Candidate {candidate['global_id']} passed semantic constraint C(SIS_i, SIS_j) = 1")
            else:
                logger.debug(f"[LOGIC]    Candidate {candidate['global_id']} failed semantic constraint C(SIS_i, SIS_j) = 0 (VETO)")
        
        logger.info(f"[LOGIC]    {len(valid_candidates)} candidate(s) passed semantic constraint C(SIS_i, SIS_j) = 1")
        
        # Step 3: Among valid candidates, pick best visual match (argmax P(Visual|T))
        best_match = None
        if valid_candidates:
            # Pick candidate with lowest distance (best visual similarity)
            best_match = min(valid_candidates, key=lambda c: c.get("distance", float('inf')))
            distance = best_match.get("distance")
            visual_similarity = max(0.0, 1.0 - (distance / 2.0)) if distance is not None else 0.9
            logger.info(f"[LOGIC]    Best match: Global ID '{best_match['global_id']}' (P(Visual|T) = {visual_similarity:.3f})")
        
        # Step 4: If no valid candidates from vector search, try semantic-only fallback
        if best_match is None and self.semantic_fallback:
            # Semantic-only fallback: search by semantic attributes
            if new_sis.rigid.color or new_sis.rigid.vehicle_type:
                logger.info(f"[LOGIC]    No valid vector candidates. Trying semantic-only search...")
                semantic_candidates = self.memory.search_by_semantic(
                    color=new_sis.rigid.color,
                    vehicle_type=new_sis.rigid.vehicle_type,
                    limit=self.semantic_limit
                )
                
                logger.info(f"[LOGIC]    Found {len(semantic_candidates)} semantic candidate(s)")
                
                # Filter by constraint (should all pass, but check anyway for safety)
                valid_semantic = []
                for candidate in semantic_candidates:
                    old_sis = candidate.get("sis")
                    if old_sis is None:
                        old_sis = SemanticIdentityState.from_legacy_metadata(candidate.get("metadata", {}))
                    
                    # Check constraint (should pass since we matched by semantic attributes)
                    scs_result = compute_semantic_consistency_score(old_sis, new_sis)
                    if scs_result:
                        valid_semantic.append(candidate)
                
                if valid_semantic:
                    # Use most recent semantic match (already sorted by recency)
                    best_match = valid_semantic[0]
                    logger.info(f"[LOGIC]    Semantic fallback match: Global ID '{best_match['global_id']}'")
        
        # FIX: Protect state modifications with lock
        async with self.track_lock:
            if best_match is None:
                # No match found - new vehicle, confirm and save
                logger.info(f"[LOGIC]    No history found for Track #{track_id}. New vehicle detected.")
                global_id = str(uuid.uuid4())
                
                # Add history entry to new SIS
                new_sis.add_history_entry(cam_id, track_id, vlm_attributes)
                
                # Save to Global Identity Registry (promotion from probationary to active)
                self.memory.save_state(
                    global_id=global_id,
                    vector=vector,
                    metadata=new_sis
                )
                
                # Track mapping
                self.track_to_global_id[(cam_id, track_id)] = global_id
                
                # Mark track as validated (passed SIS validation)
                track_key = (cam_id, track_id)
                self.track_validated[track_key] = True
                
                # Clear retry counter on success
                if track_key in self.track_validation_attempts:
                    del self.track_validation_attempts[track_key]
                
                current_desc = self._format_vehicle_description(vlm_attributes)
                logger.info(f"[GOVERNOR] >> CONFIRMATION <<")
                logger.info(f"           - Reason: New vehicle detected ({current_desc}).")
                logger.info(f"           - Action: Creating new Global ID '{global_id}'.")
                logger.info(f"           - Track Status: VALIDATED (no longer tentative)")
                logger.info(f"           - Visual Update: Draw GREEN BORDER.")
                return VetoResult.CONFIRM_MATCH
            
            # We have a match - get existing SIS
            old_sis = best_match.get("sis")
            if old_sis is None:
                # Legacy format - convert to SIS
                old_sis = SemanticIdentityState.from_legacy_metadata(best_match.get("metadata", {}))
            
            # Compute visual similarity for logging
            distance = best_match.get("distance")
            visual_similarity = None
            if distance is not None:
                visual_similarity = max(0.0, 1.0 - (distance / 2.0))
            else:
                visual_similarity = 0.9  # Default for semantic-only matches
            
            global_id = best_match["global_id"]
            history_desc = self._format_vehicle_description(best_match.get("metadata", {}))
            
            # If VLM is unavailable, skip semantic comparison and use vector matching only
            if not self.governor_available:
                # Vector-only matching: confirm match and update memory
                logger.info(f"[LOGIC]    HISTORY FOUND: Track #{track_id} matches Global ID '{global_id}' (Vector similarity).")
                
                # Update SIS with new observation
                old_sis.update_from_vlm(vlm_attributes)
                old_sis.add_history_entry(cam_id, track_id, vlm_attributes, distance)
                
                self.memory.save_state(
                    global_id=global_id,
                    vector=vector,
                    metadata=old_sis
                )
                
                # Track mapping
                self.track_to_global_id[(cam_id, track_id)] = global_id
                
                # Mark track as validated
                track_key = (cam_id, track_id)
                self.track_validated[track_key] = True
                
                # Clear retry counter on success
                if track_key in self.track_validation_attempts:
                    del self.track_validation_attempts[track_key]
                
                logger.info(f"[GOVERNOR] >> CONFIRMATION <<")
                logger.info(f"           - Reason: Vector similarity match.")
                logger.info(f"           - Action: Merging Track #{track_id} into Global ID '{global_id}'.")
                logger.info(f"           - Track Status: VALIDATED (no longer tentative)")
                logger.info(f"           - Visual Update: Draw GREEN BORDER.")
                return VetoResult.CONFIRM_MATCH
            
            # We have semantic attributes - verify constraint is satisfied (should be, since we filtered)
            # But double-check for safety
            scs_result = compute_semantic_consistency_score(old_sis, new_sis)
            
            logger.info(f"[LOGIC]    HISTORY FOUND: Track #{track_id} was previously identified as \"{history_desc}\".")
            logger.info(f"[LOGIC]    P(Visual|T) = {visual_similarity:.3f} (visual similarity score)")
            logger.info(f"[LOGIC]    Computing C(SIS_old, SIS_new)...")
            
            if not scs_result:
                # SCS = FALSE: Semantic Veto triggered (shouldn't happen if filtering worked correctly)
                current_desc = self._format_vehicle_description(vlm_attributes)
                
                # Determine mismatch reason from SIS comparison
                old_rigid = old_sis.rigid
                new_rigid = new_sis.rigid
                
                mismatch_reason = ""
                if old_rigid.color and new_rigid.color and old_rigid.color != new_rigid.color:
                    mismatch_reason = f"Color Mismatch ({old_rigid.color.capitalize()} != {new_rigid.color.capitalize()})."
                elif old_rigid.vehicle_type and new_rigid.vehicle_type and old_rigid.vehicle_type != new_rigid.vehicle_type:
                    mismatch_reason = f"Semantic Mismatch ({old_rigid.vehicle_type.capitalize()} != {new_rigid.vehicle_type.capitalize()})."
                else:
                    mismatch_reason = "Semantic Inconsistency Detected."
                
                logger.warning(f"[GOVERNOR] >> VETO TRIGGERED <<")
                logger.warning(f"           - P(Visual|T) = {visual_similarity:.3f} (high visual similarity)")
                logger.warning(f"           - C(SIS_old, SIS_new) = 0 (FALSE) - Semantic constraint violated")
                logger.warning(f"           - Decision: VETO (semantic constraint overrides visual similarity)")
                logger.warning(f"           - Reason: {mismatch_reason}")
                logger.warning(f"           - Action: Marking Track #{track_id} as 'ID_SWITCH'.")
                logger.warning(f"           - Track Status: INVALID (association severed)")
                logger.warning(f"           - Visual Update: Draw RED BORDER.")
                
                # Mark track as invalid (association severed)
                track_key = (cam_id, track_id)
                self.track_validated[track_key] = False  # Track is no longer valid
                
                # Store SIS information for SVSR tracking
                self.veto_sis_info[track_key] = (old_sis, new_sis)
                
                # Create new global_id for this track (veto - don't merge)
                # Save to Global Identity Registry as separate entry (association blocked)
                new_global_id = str(uuid.uuid4())
                new_sis.add_history_entry(cam_id, track_id, vlm_attributes)
                self.memory.save_state(
                    global_id=new_global_id,
                    vector=vector,
                    metadata=new_sis
                )
                self.track_to_global_id[(cam_id, track_id)] = new_global_id
                
                return VetoResult.VETO_ID_SWITCH
            
            # SCS = TRUE: Semantic constraint satisfied
            # Constrained optimization succeeds: argmax P(Visual|T) subject to C(SIS_i, SIS_j) = 1
            # Both visual similarity AND semantic consistency are satisfied
            old_sis.update_from_vlm(vlm_attributes)
            old_sis.add_history_entry(cam_id, track_id, vlm_attributes, distance)
            
            # Save updated state to Global Identity Registry (promotion confirmed)
            self.memory.save_state(
                global_id=global_id,
                vector=vector,
                metadata=old_sis
            )
            
            # Track mapping
            self.track_to_global_id[(cam_id, track_id)] = global_id
            
            # Mark track as validated (passed semantic constraint)
            track_key = (cam_id, track_id)
            self.track_validated[track_key] = True
            
            # Clear retry counter on success
            if track_key in self.track_validation_attempts:
                del self.track_validation_attempts[track_key]
            
            current_desc = self._format_vehicle_description(vlm_attributes)
            logger.info(f"[GOVERNOR] >> CONFIRMATION <<")
            logger.info(f"           - P(Visual|T) = {visual_similarity:.3f} (visual similarity)")
            logger.info(f"           - C(SIS_old, SIS_new) = 1 (TRUE) - Semantic constraint satisfied")
            logger.info(f"           - Decision: CONFIRM (both visual and semantic criteria met)")
            logger.info(f"           - Action: Merging {cam_id} Track #{track_id} into Global ID '{global_id}' ({current_desc}).")
            logger.info(f"           - Track Status: VALIDATED (no longer tentative)")
            logger.info(f"           - Visual Update: Draw GREEN BORDER.")
            
            return VetoResult.CONFIRM_MATCH
    
    async def reset_track(self, track_id: int, cam_id: Optional[str] = None) -> None:
        """
        Reset track stability, frames cache, and verification status for a given track_id.
        
        FIX: Made async and thread-safe with lock.
        
        Args:
            track_id: Track identifier to reset.
            cam_id: Optional camera identifier for precise tracking.
        """
        # FIX: Use lock for thread-safe cleanup
        async with self.track_lock:
            if track_id in self.track_stability:
                del self.track_stability[track_id]
            if track_id in self.track_frames:
                # FIX: Clear frame references to help GC
                self.track_frames[track_id].clear()
                del self.track_frames[track_id]
            
            # Remove track mapping and validation status if cam_id provided
            if cam_id:
                track_key = (cam_id, track_id)
                if track_key in self.track_to_global_id:
                    del self.track_to_global_id[track_key]
                if track_key in self.track_validated:
                    del self.track_validated[track_key]
                if track_key in self.track_last_embedding:
                    del self.track_last_embedding[track_key]
                if track_key in self.track_embedding_count:
                    del self.track_embedding_count[track_key]
                if track_key in self.veto_sis_info:
                    del self.veto_sis_info[track_key]
    
    def get_track_stability(self, track_id: int) -> int:
        """
        Get current frame count for a track.
        
        Args:
            track_id: Track identifier.
            
        Returns:
            Number of frames accumulated for this track.
        """
        return self.track_stability.get(track_id, 0)
    
    def get_veto_sis_info(self, cam_id: str, track_id: int) -> Optional[Tuple[SemanticIdentityState, SemanticIdentityState]]:
        """
        Get SIS information for a vetoed track (for SVSR tracking).
        
        Args:
            cam_id: Camera identifier
            track_id: Track ID
            
        Returns:
            Tuple of (old_sis, new_sis) if available, None otherwise
        """
        track_key = (cam_id, track_id)
        return self.veto_sis_info.get(track_key)
