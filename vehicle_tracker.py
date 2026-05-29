"""
Vehicle Tracking System for Parking Detection
Implements ByteTrack-like functionality for vehicle tracking
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from filterpy.kalman import KalmanFilter
import time
from datetime import datetime
from dataclasses import dataclass


@dataclass
class Track:
    """Represents a tracked vehicle"""
    track_id: int
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    status: str  # 'parked', 'stopped', or 'searching'
    parking_slot: Optional[int] = None
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    last_seen: datetime = None
    position_history: List[Tuple[int, int]] = None
    
    def __post_init__(self):
        if self.last_seen is None:
            self.last_seen = datetime.now()
        if self.position_history is None:
            self.position_history = []


class VehicleTracker:
    """
    Vehicle tracking system with ByteTrack-like functionality
    """
    
    def __init__(self, track_thresh: float = 0.5, track_buffer: int = 30):
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.tracks: Dict[int, Track] = {}
        self.next_track_id = 1
        self.frame_count = 0
        self.max_disappeared = 50  # frames before removing track
        
        # Movement detection parameters
        self.movement_threshold = 10  # pixels
        self.position_history_length = 5
        
        # Parking events log
        self.parking_events = []
    
    def update(self, detections: List[Dict]) -> List[Track]:
        """
        Update tracker with new detections
        detections: List of {'bbox': (x1, y1, x2, y2), 'confidence': float}
        """
        self.frame_count += 1
        current_time = datetime.now()
        
        # Predict track positions using Kalman filter
        for track_id, track in self.tracks.items():
            self._predict_track_position(track)
        
        # Match detections to existing tracks
        matched_detections, unmatched_detections = self._match_detections_to_tracks(detections)
        
        # Update matched tracks
        for detection, track_id in matched_detections:
            self._update_track(track_id, detection, current_time)
        
        # Create new tracks for unmatched detections
        for detection in unmatched_detections:
            self._create_new_track(detection, current_time)
        
        # Remove old tracks
        self._remove_old_tracks(current_time)
        
        # Update vehicle status (moving/stopped)
        self._update_vehicle_status()
        
        # Check parking status
        self._check_parking_status()
        
        return list(self.tracks.values())
    
    def _predict_track_position(self, track: Track):
        """Simple position prediction (could be enhanced with Kalman filter)"""
        # For now, keep current position (can be enhanced with Kalman prediction)
        pass
    
    def _match_detections_to_tracks(self, detections: List[Dict]) -> Tuple[List[Tuple[Dict, int]], List[Dict]]:
        """Match detections to existing tracks using IoU"""
        matched = []
        unmatched = detections.copy()
        used_track_ids = set()
        
        for detection in detections:
            best_iou = 0
            best_track_id = None
            
            for track_id, track in self.tracks.items():
                if track_id in used_track_ids:
                    continue
                
                iou = self._calculate_iou(detection['bbox'], track.bbox)
                if iou > best_iou and iou > 0.3:  # IoU threshold
                    best_iou = iou
                    best_track_id = track_id
            
            if best_track_id:
                matched.append((detection, best_track_id))
                used_track_ids.add(best_track_id)
                unmatched.remove(detection)
        
        return matched, unmatched
    
    def _calculate_iou(self, bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate Intersection over Union"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def _update_track(self, track_id: int, detection: Dict, current_time: datetime):
        """Update existing track with new detection"""
        track = self.tracks[track_id]
        
        # Update position history
        center_x = (detection['bbox'][0] + detection['bbox'][2]) // 2
        center_y = (detection['bbox'][1] + detection['bbox'][3]) // 2
        
        if len(track.position_history) >= self.position_history_length:
            track.position_history.pop(0)
        track.position_history.append((center_x, center_y))
        
        # Update track info
        track.bbox = detection['bbox']
        track.confidence = detection['confidence']
        track.last_seen = current_time
    
    def _create_new_track(self, detection: Dict, current_time: datetime):
        """Create new track from detection"""
        center_x = (detection['bbox'][0] + detection['bbox'][2]) // 2
        center_y = (detection['bbox'][1] + detection['bbox'][3]) // 2
        
        track = Track(
            track_id=self.next_track_id,
            bbox=detection['bbox'],
            confidence=detection['confidence'],
            status='searching',  # Default to searching for new tracks
            last_seen=current_time,
            position_history=[(center_x, center_y)]
        )
        
        self.tracks[self.next_track_id] = track
        self.next_track_id += 1
    
    def _remove_old_tracks(self, current_time: datetime):
        """Remove tracks that haven't been seen for a while"""
        tracks_to_remove = []
        
        for track_id, track in self.tracks.items():
            time_diff = (current_time - track.last_seen).total_seconds()
            if time_diff > self.max_disappeared * 0.1:  # Assuming 10 FPS
                # Log exit event if vehicle was parked
                if track.parking_slot is not None and track.exit_time is None:
                    track.exit_time = current_time
                    self._log_parking_event(track, 'exit')
                
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
    
    def _update_vehicle_status(self):
        """Update vehicle status with three-tier classification: parked, stopped, searching"""
        for track in self.tracks.values():
            # If vehicle is assigned to a parking slot, consider it parked
            if track.parking_slot is not None:
                track.status = 'parked'
                continue
            
            # For vehicles not in parking slots, check movement history
            if len(track.position_history) >= 3:
                # Calculate movement over recent frames
                positions = track.position_history[-3:]
                total_movement = 0
                
                for i in range(1, len(positions)):
                    dx = positions[i][0] - positions[i-1][0]
                    dy = positions[i][1] - positions[i-1][1]
                    total_movement += np.sqrt(dx**2 + dy**2)
                
                avg_movement = total_movement / (len(positions) - 1)
                
                if avg_movement < self.movement_threshold:
                    track.status = 'stopped'  # Not moving, not in parking slot
                else:
                    track.status = 'searching'  # Actually moving
            else:
                # For new tracks with insufficient history, default to 'stopped' for single image analysis
                # This assumes most vehicles in a parking lot image are stationary
                track.status = 'stopped'
    
    def _check_parking_status(self):
        """Check if stopped vehicles are in parking slots"""
        # This would be called from the main detection system
        # where parking slot information is available
        pass
    
    def assign_parking_slot(self, track_id: int, slot_id: int, current_time: datetime):
        """Assign a parking slot to a tracked vehicle"""
        if track_id in self.tracks:
            track = self.tracks[track_id]
            if track.parking_slot is None:
                track.parking_slot = slot_id
                track.entry_time = current_time
                self._log_parking_event(track, 'entry')
    
    def remove_parking_slot(self, track_id: int, current_time: datetime):
        """Remove parking slot assignment from a tracked vehicle"""
        if track_id in self.tracks:
            track = self.tracks[track_id]
            if track.parking_slot is not None:
                track.exit_time = current_time
                self._log_parking_event(track, 'exit')
                track.parking_slot = None
    
    def _log_parking_event(self, track: Track, event_type: str):
        """Log parking entry/exit events"""
        event = {
            'track_id': track.track_id,
            'event_type': event_type,
            'parking_slot': track.parking_slot,
            'timestamp': datetime.now().isoformat(),
            'entry_time': track.entry_time.isoformat() if track.entry_time else None,
            'exit_time': track.exit_time.isoformat() if track.exit_time else None
        }
        self.parking_events.append(event)
    
    def get_parking_events(self) -> List[Dict]:
        """Get all parking events"""
        return self.parking_events
    
    def get_active_tracks(self) -> List[Track]:
        """Get all currently active tracks"""
        return list(self.tracks.values())
