"""Report generation for evaluation metrics."""

import json
from typing import Dict, Any
from datetime import datetime

from src.evaluation.metrics import SemanticViolatingSwitchRate, ResourceEfficiencyProfile


def generate_evaluation_report(
    svsr: SemanticViolatingSwitchRate,
    resources: ResourceEfficiencyProfile
) -> Dict[str, Any]:
    """
    Generate comprehensive evaluation report.
    
    Args:
        svsr: SemanticViolatingSwitchRate instance
        resources: ResourceEfficiencyProfile instance
        
    Returns:
        Dictionary with complete evaluation report
    """
    return {
        "svsr": svsr.get_report(),
        "resource_efficiency": resources.generate_report(),
        "timestamp": datetime.now().isoformat(),
        "methodology_section": "3.5.1"
    }


def export_report(report: Dict[str, Any], output_path: str) -> None:
    """
    Export report to JSON file.
    
    Args:
        report: Evaluation report dictionary
        output_path: Path to output JSON file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    
    print(f"Evaluation report exported to: {output_path}")









