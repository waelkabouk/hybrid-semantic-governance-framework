"""Evaluation metrics for HSGF as required by Section 3.5.1 of the methodology.

Implements:
- Semantic-Violating Switch Rate (SVSR)
- Resource Efficiency Profile (VRAM usage and FPS)
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import numpy as np

from src.orchestration.sis import SemanticIdentityState


@dataclass
class VRAMSample:
    """Single VRAM usage sample."""
    timestamp: float
    vram_mb: float


@dataclass
class FPSSample:
    """Single FPS sample."""
    timestamp: float
    fps: float


class SemanticViolatingSwitchRate:
    """
    Semantic-Violating Switch Rate (SVSR) metric.
    
    Tracks the frequency of ID switches between semantically incompatible objects
    (e.g., Sedan → Truck) as required by Section 3.5.1 of the methodology.
    """
    
    def __init__(self) -> None:
        """Initialize SVSR tracker."""
        self.total_id_switches: int = 0
        self.semantic_violations: int = 0
        self.violation_details: List[Dict[str, Any]] = []
    
    def record_id_switch(
        self,
        old_sis: Optional[SemanticIdentityState],
        new_sis: Optional[SemanticIdentityState],
        was_vetoed: bool
    ) -> None:
        """
        Record an ID switch and check if it's semantically violating.
        
        Args:
            old_sis: Previous Semantic Identity State (or None if new track)
            new_sis: New Semantic Identity State
            was_vetoed: Whether this switch was vetoed by semantic constraint
        """
        self.total_id_switches += 1
        
        # If vetoed, it's a semantic violation
        if was_vetoed:
            self.semantic_violations += 1
            
            # Record violation details
            violation_detail = {
                "timestamp": datetime.now().isoformat(),
                "old_attributes": self._extract_attributes(old_sis) if old_sis else None,
                "new_attributes": self._extract_attributes(new_sis) if new_sis else None,
                "reason": "Semantic constraint violation (SCS = FALSE)"
            }
            self.violation_details.append(violation_detail)
        
        # Also check if switch is semantically incompatible even if not vetoed
        # (for tracking purposes - this shouldn't happen if system works correctly)
        elif old_sis is not None and new_sis is not None:
            # Check if rigid attributes are incompatible
            old_rigid = old_sis.rigid
            new_rigid = new_sis.rigid
            
            # Check for semantic incompatibility
            is_incompatible = False
            if old_rigid.color and new_rigid.color and old_rigid.color != new_rigid.color:
                is_incompatible = True
            elif (old_rigid.vehicle_type and new_rigid.vehicle_type and 
                  old_rigid.vehicle_type != new_rigid.vehicle_type):
                is_incompatible = True
            
            if is_incompatible:
                # This shouldn't happen if system is working correctly
                # But we track it for evaluation
                self.semantic_violations += 1
                violation_detail = {
                    "timestamp": datetime.now().isoformat(),
                    "old_attributes": self._extract_attributes(old_sis),
                    "new_attributes": self._extract_attributes(new_sis),
                    "reason": "Semantic incompatibility detected (not vetoed - system error)"
                }
                self.violation_details.append(violation_detail)
    
    def _extract_attributes(self, sis: SemanticIdentityState) -> Dict[str, Any]:
        """Extract attributes from SIS for reporting."""
        return {
            "color": sis.rigid.color,
            "vehicle_type": sis.rigid.vehicle_type,
            "distinctive_marks": sis.rigid.distinctive_marks
        }
    
    def calculate_svsr(self) -> float:
        """
        Calculate Semantic-Violating Switch Rate.
        
        Returns:
            SVSR percentage: (semantic violations / total ID switches) × 100
        """
        if self.total_id_switches == 0:
            return 0.0
        
        return (self.semantic_violations / self.total_id_switches) * 100.0
    
    def get_report(self) -> Dict[str, Any]:
        """
        Get detailed SVSR report.
        
        Returns:
            Dictionary with SVSR metrics and details
        """
        return {
            "svsr_percentage": self.calculate_svsr(),
            "total_id_switches": self.total_id_switches,
            "semantic_violations": self.semantic_violations,
            "violation_details": self.violation_details,
            "timestamp": datetime.now().isoformat()
        }


class ResourceEfficiencyProfile:
    """
    Resource Efficiency Profile metric.
    
    Tracks GPU VRAM usage and FPS to validate feasibility under the 4GB VRAM constraint
    as required by Section 3.5.1 of the methodology.
    """
    
    def __init__(self, vram_constraint_mb: float = 4096.0) -> None:
        """
        Initialize Resource Efficiency Profile.
        
        Args:
            vram_constraint_mb: VRAM constraint in MB (default: 4GB = 4096 MB)
        """
        self.vram_constraint_mb = vram_constraint_mb
        self.vram_samples: List[VRAMSample] = []
        self.fps_samples: List[FPSSample] = []
        self.start_time: Optional[float] = None
    
    def record_vram_usage(self, vram_mb: float, timestamp: Optional[float] = None) -> None:
        """
        Record VRAM usage at a timestamp.
        
        Args:
            vram_mb: VRAM usage in MB
            timestamp: Timestamp (default: current time)
        """
        if timestamp is None:
            timestamp = datetime.now().timestamp()
        
        if self.start_time is None:
            self.start_time = timestamp
        
        self.vram_samples.append(VRAMSample(timestamp=timestamp, vram_mb=vram_mb))
    
    def record_fps(self, fps: float, timestamp: Optional[float] = None) -> None:
        """
        Record FPS at a timestamp.
        
        Args:
            fps: FPS value
            timestamp: Timestamp (default: current time)
        """
        if timestamp is None:
            timestamp = datetime.now().timestamp()
        
        if self.start_time is None:
            self.start_time = timestamp
        
        self.fps_samples.append(FPSSample(timestamp=timestamp, fps=fps))
    
    def validate_constraint(self) -> Dict[str, Any]:
        """
        Validate against 4GB VRAM constraint.
        
        Returns:
            Dictionary with constraint validation results
        """
        if not self.vram_samples:
            return {
                "constraint_met": True,
                "max_vram_mb": 0.0,
                "constraint_mb": self.vram_constraint_mb,
                "violations": 0,
                "message": "No VRAM samples recorded"
            }
        
        max_vram = max(sample.vram_mb for sample in self.vram_samples)
        violations = sum(1 for sample in self.vram_samples if sample.vram_mb > self.vram_constraint_mb)
        constraint_met = max_vram <= self.vram_constraint_mb
        
        return {
            "constraint_met": constraint_met,
            "max_vram_mb": max_vram,
            "constraint_mb": self.vram_constraint_mb,
            "violations": violations,
            "violation_percentage": (violations / len(self.vram_samples)) * 100.0 if self.vram_samples else 0.0,
            "message": "Constraint met" if constraint_met else f"Constraint violated: max {max_vram:.2f} MB > {self.vram_constraint_mb} MB"
        }
    
    def generate_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive resource efficiency report.
        
        Returns:
            Dictionary with VRAM usage, FPS, and constraint validation
        """
        # Calculate VRAM statistics
        vram_stats = {}
        if self.vram_samples:
            vram_values = [s.vram_mb for s in self.vram_samples]
            vram_stats = {
                "mean_mb": np.mean(vram_values),
                "median_mb": np.median(vram_values),
                "min_mb": np.min(vram_values),
                "max_mb": np.max(vram_values),
                "std_mb": np.std(vram_values),
                "sample_count": len(self.vram_samples)
            }
        
        # Calculate FPS statistics
        fps_stats = {}
        if self.fps_samples:
            fps_values = [s.fps for s in self.fps_samples]
            fps_stats = {
                "mean_fps": np.mean(fps_values),
                "median_fps": np.median(fps_values),
                "min_fps": np.min(fps_values),
                "max_fps": np.max(fps_values),
                "std_fps": np.std(fps_values),
                "sample_count": len(self.fps_samples)
            }
        
        # Validate constraint
        constraint_validation = self.validate_constraint()
        
        return {
            "vram_stats": vram_stats,
            "fps_stats": fps_stats,
            "constraint_validation": constraint_validation,
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": (
                (self.vram_samples[-1].timestamp - self.start_time) if self.vram_samples and self.start_time else 0.0
            )
        }

