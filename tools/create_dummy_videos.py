"""
Script to generate dummy video files for testing multi-camera simulation.
Creates 3 distinct videos with colored rectangles moving in different patterns.
"""

import cv2
import numpy as np
from pathlib import Path


def create_red_rectangle_left_to_right(output_path: str) -> None:
    """
    Create a video with a red rectangle moving left to right.
    
    Args:
        output_path: Path to save the output video file.
    """
    width, height = 640, 360
    fps = 30
    duration = 10  # seconds
    total_frames = fps * duration
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    rect_width = 100
    rect_height = 80
    
    for frame_num in range(total_frames):
        # Create black frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Calculate rectangle position (left to right)
        x = int((frame_num / total_frames) * (width - rect_width))
        y = height // 2 - rect_height // 2
        
        # Draw red rectangle
        cv2.rectangle(frame, (x, y), (x + rect_width, y + rect_height), (0, 0, 255), -1)
        
        out.write(frame)
    
    out.release()


def create_blue_rectangle_top_to_bottom(output_path: str) -> None:
    """
    Create a video with a blue rectangle moving top to bottom.
    
    Args:
        output_path: Path to save the output video file.
    """
    width, height = 640, 360
    fps = 30
    duration = 10  # seconds
    total_frames = fps * duration
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    rect_width = 100
    rect_height = 80
    
    for frame_num in range(total_frames):
        # Create black frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Calculate rectangle position (top to bottom)
        x = width // 2 - rect_width // 2
        y = int((frame_num / total_frames) * (height - rect_height))
        
        # Draw blue rectangle
        cv2.rectangle(frame, (x, y), (x + rect_width, y + rect_height), (255, 0, 0), -1)
        
        out.write(frame)
    
    out.release()


def create_green_rectangle_diagonal(output_path: str) -> None:
    """
    Create a video with a green rectangle moving diagonally.
    
    Args:
        output_path: Path to save the output video file.
    """
    width, height = 640, 360
    fps = 30
    duration = 10  # seconds
    total_frames = fps * duration
    
    # Define codec and create VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    rect_width = 100
    rect_height = 80
    
    for frame_num in range(total_frames):
        # Create black frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Calculate rectangle position (diagonal: top-left to bottom-right)
        progress = frame_num / total_frames
        x = int(progress * (width - rect_width))
        y = int(progress * (height - rect_height))
        
        # Draw green rectangle
        cv2.rectangle(frame, (x, y), (x + rect_width, y + rect_height), (0, 255, 0), -1)
        
        out.write(frame)
    
    out.release()


def print_completion_message() -> None:
    """Print data generation completion message."""
    print('Data Generation Complete')


def main() -> None:
    """Main function to generate all three dummy videos."""
    # Ensure output directory exists
    output_dir = Path('./data/videos')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate videos
    print("Generating Video 1: Red rectangle (left to right)...")
    create_red_rectangle_left_to_right(str(output_dir / 'cam1.mp4'))
    
    print("Generating Video 2: Blue rectangle (top to bottom)...")
    create_blue_rectangle_top_to_bottom(str(output_dir / 'cam2.mp4'))
    
    print("Generating Video 3: Green rectangle (diagonal)...")
    create_green_rectangle_diagonal(str(output_dir / 'cam3.mp4'))
    
    print_completion_message()


if __name__ == '__main__':
    main()

