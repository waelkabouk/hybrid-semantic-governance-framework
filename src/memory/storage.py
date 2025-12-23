"""LanceDB storage for Vehicle Identity State (VIS) with hierarchical SIS structure."""

import os
import json
from typing import Dict, List, Optional, Union, Any
import numpy as np
import lancedb

from src.orchestration.sis import SemanticIdentityState

# #region agent log
LOG_PATH = r"c:\Users\waelk\OneDrive\Desktop\sis\.cursor\debug.log"
def _log(hypothesis_id: str, location: str, message: str, data: dict = None):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"sessionId": "debug-session", "runId": "run1", "hypothesisId": hypothesis_id, "location": location, "message": message, "data": data or {}, "timestamp": 0}) + "\n")
    except: pass
# #endregion


class VehicleMemory:
    """
    Global Identity Registry - Disk-native vector store for vehicle identity state using LanceDB.
    
    This class implements the Global Identity Registry as defined in the methodology (Section 3.5.1).
    The Global Identity Registry stores persistent Semantic Identity States (SIS) for all vehicles
    tracked across the multi-camera network. New tracklets are denied entry into this registry
    until they pass semantic validation through the Probationary Entry Mechanism.
    
    The registry uses LanceDB as the underlying storage mechanism, providing:
    - Persistent SIS storage: SIS_i = {A_rigid, A_transient, H_history}
    - Vector similarity search for visual association
    - Disk-native operation for memory efficiency
    """
    
    def __init__(self, uri: str = "./data/lancedb") -> None:
        """
        Initialize VehicleMemory connection.
        
        Args:
            uri: Path to LanceDB database directory.
        """
        # Ensure directory exists
        # #region agent log
        _log("H5", "storage.py:25", "before makedirs", {"uri": uri})
        # #endregion
        try:
            os.makedirs(uri, exist_ok=True)
            # #region agent log
            _log("H5", "storage.py:29", "after makedirs")
            # #endregion
        except Exception as e:
            # #region agent log
            _log("H5", "storage.py:32", "makedirs error", {"error": str(e), "type": type(e).__name__})
            # #endregion
            raise
        
        # Connect to LanceDB
        # #region agent log
        _log("H5", "storage.py:37", "before lancedb.connect", {"uri": uri})
        # #endregion
        try:
            self.db = lancedb.connect(uri)
            # #region agent log
            _log("H5", "storage.py:41", "after lancedb.connect", {"table_names": self.db.table_names()})
            # #endregion
            import logging
            logger = logging.getLogger(__name__)
            logger.info(f"[MEMORY]   LanceDB Connected: {uri} (Disk-Native)")
        except Exception as e:
            # #region agent log
            _log("H5", "storage.py:44", "lancedb.connect error", {"error": str(e), "type": type(e).__name__})
            # #endregion
            raise
        
        # Create table if it doesn't exist
        # #region agent log
        _log("H5", "storage.py:49", "checking table existence", {"has_vehicles": "vehicles" in self.db.table_names()})
        # #endregion
        if "vehicles" not in self.db.table_names():
            # Create table with empty data to establish schema
            # LanceDB will infer schema from the first insert
            # We create with a dummy entry then delete it
            # #region agent log
            _log("H5", "storage.py:55", "before create_table")
            # #endregion
            try:
                # Create dummy SIS structure
                dummy_sis = SemanticIdentityState()
                dummy_data = [{
                    "global_id": "",
                    "vector": [0.0] * 768,  # 768-dimensional vector
                    "metadata": json.dumps(dummy_sis.to_dict())
                }]
                self.table = self.db.create_table("vehicles", data=dummy_data, mode="overwrite")
                # #region agent log
                _log("H5", "storage.py:64", "after create_table")
                # #endregion
                # Delete the dummy entry
                self.table.delete("global_id = ''")
                # #region agent log
                _log("H5", "storage.py:68", "after delete dummy entry")
                # #endregion
            except Exception as e:
                # #region agent log
                _log("H5", "storage.py:71", "create_table error", {"error": str(e), "type": type(e).__name__})
                # #endregion
                raise
        else:
            # #region agent log
            _log("H5", "storage.py:76", "opening existing table")
            # #endregion
            try:
                self.table = self.db.open_table("vehicles")
                # #region agent log
                _log("H5", "storage.py:80", "after open_table")
                # #endregion
            except Exception as e:
                # #region agent log
                _log("H5", "storage.py:83", "open_table error", {"error": str(e), "type": type(e).__name__})
                # #endregion
                raise
    
    def save_state(
        self,
        global_id: str,
        vector: Union[np.ndarray, List[float]],
        metadata: Union[Dict[str, Any], SemanticIdentityState]
    ) -> None:
        """
        Save vehicle state to LanceDB.
        
        Args:
            global_id: Unique identifier (UUID string).
            vector: 768-dimensional vector (numpy array or list).
            metadata: Either a SemanticIdentityState object or legacy flat dict.
                     If legacy dict, it will be converted to SIS structure.
        """
        # Ensure vector is numpy array
        if isinstance(vector, list):
            vector = np.array(vector, dtype=np.float32)
        elif isinstance(vector, np.ndarray):
            vector = vector.astype(np.float32)
        else:
            raise TypeError(f"Vector must be numpy array or list, got {type(vector)}")
        
        # Validate vector dimension
        if len(vector.shape) != 1:
            raise ValueError(f"Vector must be 1-dimensional, got shape {vector.shape}")
        if vector.shape[0] != 768:
            raise ValueError(f"Vector must be 768-dimensional, got {vector.shape[0]}")
        
        # Convert metadata to SIS structure if needed
        if isinstance(metadata, SemanticIdentityState):
            sis = metadata
        else:
            # Legacy format: convert to SIS structure
            sis = SemanticIdentityState.from_legacy_metadata(metadata)
        
        # Convert SIS to JSON string
        metadata_json = json.dumps(sis.to_dict())
        
        # Prepare data for insertion
        data = [{
            "global_id": global_id,
            "vector": vector.tolist(),  # LanceDB expects list format
            "metadata": metadata_json
        }]
        
        # FIX: Atomic upsert to prevent race conditions
        # Use LanceDB's built-in upsert mechanism if available, otherwise use delete-then-insert
        # FIX: Sanitize global_id to prevent SQL injection (though LanceDB uses parameterized queries)
        # For safety, validate global_id is a valid UUID string
        import re
        uuid_pattern = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', re.IGNORECASE)
        if not uuid_pattern.match(global_id):
            raise ValueError(f"Invalid global_id format: {global_id} (must be UUID)")
        
        # FIX: Use parameterized query to prevent injection
        # LanceDB's where() method should handle this, but we validate input anyway
        try:
            # Try to find existing record using safe query
            # Note: LanceDB's where() uses parameterized queries internally, but we validate input
            existing = self.table.search().where(f"global_id = '{global_id}'").to_pandas()
            if not existing.empty:
                # Delete existing record atomically
                self.table.delete(f"global_id = '{global_id}'")
        except Exception as e:
            # If search/delete fails, log and continue with insert (might be new record)
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Error during upsert delete for global_id {global_id}: {e}")
        
        # Insert the new/updated record
        # FIX: This is not fully atomic, but LanceDB doesn't support true upsert
        # In production, consider using a transaction or database that supports atomic upsert
        self.table.add(data)
    
    def search_by_vector(
        self,
        vector: Union[np.ndarray, List[float]],
        limit: int = 1,
        top_k: Optional[int] = None,
        max_distance: Optional[float] = None
    ) -> Union[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Search for closest matching vehicle(s) by vector similarity.
        
        Implements top-k candidate search with distance threshold for proper constrained optimization
        as per methodology Section 3.2: argmax P(Visual|T) subject to C(SIS_i, SIS_j) = 1
        
        Args:
            vector: 768-dimensional query vector (numpy array or list).
            limit: Number of results to return (default: 1, for backward compatibility).
                   If top_k is provided, limit is ignored.
            top_k: Number of top candidates to return (default: None, uses limit).
            max_distance: Maximum cosine distance threshold (default: None, no threshold).
                          Candidates with distance > max_distance are filtered out.
            
        Returns:
            If limit=1 and top_k=None: Single dictionary with keys: global_id, vector, metadata (dict), 
                                       sis (SemanticIdentityState), distance, or None if no results.
            If top_k is provided or limit > 1: List of dictionaries, each with same structure.
            Empty list if no results found.
        """
        # Ensure vector is numpy array
        if isinstance(vector, list):
            vector = np.array(vector, dtype=np.float32)
        elif isinstance(vector, np.ndarray):
            vector = vector.astype(np.float32)
        else:
            raise TypeError(f"Vector must be numpy array or list, got {type(vector)}")
        
        # Validate vector dimension
        if len(vector.shape) != 1:
            raise ValueError(f"Vector must be 1-dimensional, got shape {vector.shape}")
        if vector.shape[0] != 768:
            raise ValueError(f"Vector must be 768-dimensional, got {vector.shape[0]}")
        
        # Determine how many candidates to fetch
        # If top_k is provided, use it; otherwise use limit
        # Fetch more than needed if max_distance is set, to account for filtering
        fetch_limit = top_k if top_k is not None else limit
        if max_distance is not None and fetch_limit > 0:
            # Fetch extra candidates to account for distance filtering
            fetch_limit = max(fetch_limit * 2, 10)
        
        # Perform vector search
        results = self.table.search(vector.tolist()).limit(fetch_limit).to_pandas()
        
        # Check if results found
        if results.empty:
            # Return None for backward compatibility if limit=1, empty list otherwise
            if limit == 1 and top_k is None:
                return None
            return []
        
        # Process results into list of candidate dictionaries
        candidates = []
        target_count = top_k if top_k is not None else limit
        
        for idx, row in results.iterrows():
            # Get distance (cosine distance from LanceDB)
            distance = row.get("_distance", None)
            
            # Apply distance threshold if specified
            if max_distance is not None and distance is not None:
                if distance > max_distance:
                    continue  # Skip this candidate
            
            # Parse metadata JSON and convert to SIS structure
            metadata_dict = json.loads(row["metadata"])
            
            # Try to parse as SIS structure, fallback to legacy format
            try:
                sis = SemanticIdentityState.from_dict(metadata_dict)
            except (KeyError, TypeError):
                # Legacy format - convert to SIS
                sis = SemanticIdentityState.from_legacy_metadata(metadata_dict)
            
            candidate = {
                "global_id": row["global_id"],
                "vector": np.array(row["vector"]),
                "metadata": metadata_dict,  # Keep dict for backward compatibility
                "sis": sis,  # Add SIS object
                "distance": distance  # Include distance
            }
            candidates.append(candidate)
            
            # Stop if we have enough candidates
            if len(candidates) >= target_count:
                break
        
        # Return format: None for backward compatibility (limit=1, top_k=None), list otherwise
        if limit == 1 and top_k is None and len(candidates) == 1:
            return candidates[0]
        elif limit == 1 and top_k is None and len(candidates) == 0:
            return None
        else:
            return candidates
    
    def search_by_semantic(
        self,
        color: str,
        vehicle_type: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Search for vehicles by semantic attributes (color + vehicle_type).
        
        This method provides semantic-only matching fallback when vector matching fails
        or produces poor results. Used for cross-camera identity matching when visual
        embeddings are not robust enough.
        
        Args:
            color: Vehicle color (e.g., "red", "silver", "blue").
            vehicle_type: Vehicle type (e.g., "car", "truck", "sedan").
            limit: Maximum number of candidates to return (default: 10).
            
        Returns:
            List of candidate dictionaries, each with keys: global_id, vector, metadata (dict),
            sis (SemanticIdentityState), distance (None for semantic search).
            Candidates are sorted by recency (most recent H_history entry first).
            Empty list if no matches found.
        """
        # Normalize inputs
        color = color.lower().strip() if color else ""
        vehicle_type = vehicle_type.lower().strip() if vehicle_type else ""
        
        if not color and not vehicle_type:
            # Need at least one attribute to search
            return []
        
        # Get all entries from the table
        # Note: This loads all entries into memory - acceptable for small to medium datasets
        # For very large datasets, consider adding indexed semantic search in LanceDB
        try:
            all_data = self.table.to_pandas()
        except Exception as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Error loading all data for semantic search: {e}")
            return []
        
        if all_data.empty:
            return []
        
        # Filter by semantic attributes
        candidates = []
        
        for idx, row in all_data.iterrows():
            # Parse metadata JSON and convert to SIS structure
            try:
                metadata_dict = json.loads(row["metadata"])
            except (json.JSONDecodeError, TypeError):
                continue  # Skip invalid entries
            
            # Try to parse as SIS structure, fallback to legacy format
            try:
                sis = SemanticIdentityState.from_dict(metadata_dict)
            except (KeyError, TypeError):
                # Legacy format - convert to SIS
                sis = SemanticIdentityState.from_legacy_metadata(metadata_dict)
            
            # Check if semantic attributes match
            rigid = sis.rigid
            match_color = False
            match_type = False
            
            # Color matching (case-insensitive)
            if color:
                candidate_color = rigid.color.lower().strip() if rigid.color else ""
                if candidate_color == color:
                    match_color = True
            else:
                match_color = True  # No color specified, don't filter by color
            
            # Vehicle type matching (case-insensitive, with normalization)
            if vehicle_type:
                candidate_type = rigid.vehicle_type.lower().strip() if rigid.vehicle_type else ""
                
                # Normalize vehicle types for comparison (same as in compute_semantic_consistency_score)
                type_normalizations = {
                    "sedan": "car",
                    "coupe": "car",
                    "hatchback": "car",
                    "wagon": "car",
                    "pickup": "truck",
                    "pick-up": "truck"
                }
                
                candidate_type_norm = type_normalizations.get(candidate_type, candidate_type)
                query_type_norm = type_normalizations.get(vehicle_type, vehicle_type)
                
                if candidate_type_norm == query_type_norm:
                    match_type = True
            else:
                match_type = True  # No type specified, don't filter by type
            
            # If both attributes match (or weren't specified), add to candidates
            if match_color and match_type:
                # Get most recent history entry timestamp for sorting
                most_recent_timestamp = ""
                if sis.history:
                    # Sort by timestamp (most recent first)
                    sorted_history = sorted(sis.history, key=lambda h: h.timestamp, reverse=True)
                    most_recent_timestamp = sorted_history[0].timestamp if sorted_history else ""
                
                candidate = {
                    "global_id": row["global_id"],
                    "vector": np.array(row["vector"]),
                    "metadata": metadata_dict,
                    "sis": sis,
                    "distance": None,  # No distance for semantic search
                    "_semantic_timestamp": most_recent_timestamp  # For sorting
                }
                candidates.append(candidate)
        
        # Sort by recency (most recent first)
        candidates.sort(key=lambda c: c.get("_semantic_timestamp", ""), reverse=True)
        
        # Remove temporary sorting field
        for candidate in candidates:
            candidate.pop("_semantic_timestamp", None)
        
        # Return limited results
        return candidates[:limit]

