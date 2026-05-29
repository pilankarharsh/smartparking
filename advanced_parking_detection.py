"""
Advanced Parking Spot Detection with Deep Learning
This version uses perspective transformation and contour detection
"""

import cv2
import numpy as np
from ultralytics import YOLO
import json
from pathlib import Path
from datetime import datetime
from vehicle_tracker import VehicleTracker, Track


class AdvancedParkingDetector:
    """
    Advanced parking detection using:
    1. YOLOv8 for vehicle detection
    2. Manually marked parking slots for accuracy
    """
    
    def __init__(self, marked_slots_path=None):
        """Initialize the detector"""
        self.model = YOLO('yolov8n.pt')
        self.marked_slots_path = marked_slots_path or 'backend/marked_slots/marked_slots.json'
        self.marked_slots = self.load_marked_slots()
        
        # Initialize vehicle tracker
        self.tracker = VehicleTracker(track_thresh=0.5, track_buffer=30)
        self.tracking_enabled = True
        
    def load_marked_slots(self):
        """Load manually marked parking slots"""
        try:
            with open(self.marked_slots_path, 'r') as f:
                data = json.load(f)
            return data
        except FileNotFoundError:
            print(f"Warning: {self.marked_slots_path} not found. Using auto-detection.")
            return []
    
    def detect_parking_region(self, image):
        """
        Automatically detect the parking region using color and edge detection
        """
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Detect dark areas (asphalt/concrete)
        lower_gray = np.array([0, 0, 0])
        upper_gray = np.array([180, 50, 150])
        mask = cv2.inRange(hsv, lower_gray, upper_gray)
        
        # Morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Get largest contour (parking area)
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            return (x, y, w, h)
        
        return None
    
    def detect_parking_lines_advanced(self, image, region=None):
        """
        Advanced parking line detection
        """
        if region:
            x, y, w, h = region
            roi = image[y:y+h, x:x+w]
        else:
            roi = image
        
        # Convert to grayscale
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Edge detection
        edges = cv2.Canny(enhanced, 30, 100)
        
        # Detect lines
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=30,
            minLineLength=40,
            maxLineGap=15
        )
        
        return lines, edges
    
    def cluster_lines(self, lines, orientation='vertical', tolerance=10):
        """
        Cluster parallel lines together
        """
        if lines is None:
            return []
        
        clusters = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line angle
            angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            
            # Filter by orientation
            if orientation == 'vertical':
                if not (80 < angle < 100):
                    continue
                position = x1
            else:  # horizontal
                if not (angle < 10 or angle > 170):
                    continue
                position = y1
            
            # Find matching cluster
            matched = False
            for cluster in clusters:
                if abs(cluster['position'] - position) < tolerance:
                    cluster['lines'].append(line)
                    cluster['position'] = np.mean([cluster['position'], position])
                    matched = True
                    break
            
            if not matched:
                clusters.append({
                    'position': position,
                    'lines': [line]
                })
        
        return clusters
    
    def create_parking_spaces_from_lines(self, vertical_clusters, horizontal_clusters, image_shape):
        """
        Create parking space rectangles from detected line clusters
        """
        parking_spaces = []
        
        # Sort clusters by position
        vertical_sorted = sorted(vertical_clusters, key=lambda x: x['position'])
        horizontal_sorted = sorted(horizontal_clusters, key=lambda x: x['position'])
        
        # Create grid from line intersections
        for i in range(len(vertical_sorted) - 1):
            for j in range(len(horizontal_sorted) - 1):
                x1 = int(vertical_sorted[i]['position'])
                x2 = int(vertical_sorted[i + 1]['position'])
                y1 = int(horizontal_sorted[j]['position'])
                y2 = int(horizontal_sorted[j + 1]['position'])
                
                # Validate space size
                width = x2 - x1
                height = y2 - y1
                
                if 30 < width < 200 and 30 < height < 200:
                    parking_spaces.append({
                        'id': len(parking_spaces),
                        'coords': (x1, y1, x2, y2),
                        'occupied': False
                    })
        
        return parking_spaces
    
    def detect_vehicles_yolo(self, image):
        """Detect vehicles using YOLOv8 with tracking"""
        results = self.model(image, classes=[2, 3, 5, 7], verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                
                detections.append({
                    'bbox': (int(x1), int(y1), int(x2), int(y2)),
                    'confidence': float(conf)
                })
        
        # Update tracker with new detections
        if self.tracking_enabled:
            tracked_vehicles = self.tracker.update(detections)
            return tracked_vehicles
        else:
            # Return traditional detections if tracking is disabled
            return detections
    
    def convert_marked_slots_to_spaces(self, marked_slots):
        """Convert marked slots format to parking spaces format"""
        parking_spaces = []
        for slot in marked_slots:
            parking_spaces.append({
                'id': slot.get('slot_id', len(parking_spaces)),
                'corners': slot['corners'],
                'occupied': False
            })
        return parking_spaces
    
    def calculate_polygon_overlap(self, corners, bbox):
        """Calculate overlap between polygon corners and bounding box"""
        # Create polygon from corners
        poly = np.array(corners, dtype=np.int32)
        
        # Create rectangle from bbox
        x1, y1, x2, y2 = bbox
        rect = np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], dtype=np.int32)
        
        # Calculate intersection area
        try:
            # Use OpenCV's intersection area calculation
            intersection_area = cv2.intersectConvexConvex(poly, rect)[1]
            if intersection_area is None or intersection_area <= 0:
                return 0.0
            
            # Calculate polygon area
            poly_area = cv2.contourArea(poly)
            rect_area = (x2 - x1) * (y2 - y1)
            
            # Return overlap ratio
            return intersection_area / min(poly_area, rect_area) if min(poly_area, rect_area) > 0 else 0.0
        except:
            # Fallback to simple bounding box overlap
            return self.calculate_iou(self.get_bounds_from_corners(corners), bbox)
    
    def get_bounds_from_corners(self, corners):
        """Get bounding box from corner points"""
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        return (min(xs), min(ys), max(xs), max(ys))
    
    def calculate_iou(self, box1, box2):
        """Calculate Intersection over Union"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 < x1 or y2 < y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def process_full_pipeline(self, image_path, auto_detect=False):
        """
        Full processing pipeline
        """
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        result_image = image.copy()
        
        print("Step 1: Detecting vehicles...")
        vehicles = self.detect_vehicles_yolo(image)
        print(f"Found {len(vehicles)} vehicles")
        
        # Use manually marked slots if available
        if self.marked_slots:
            print("Step 2: Using manually marked parking slots...")
            parking_spaces = self.convert_marked_slots_to_spaces(self.marked_slots)
        elif auto_detect:
            print("Step 2: Auto-detecting parking region...")
            parking_region = self.detect_parking_region(image)
            
            print("Step 3: Detecting parking lines...")
            lines, edges = self.detect_parking_lines_advanced(image, parking_region)
            
            if lines is not None and len(lines) > 4:
                print("Step 4: Clustering lines...")
                vertical_clusters = self.cluster_lines(lines, 'vertical', tolerance=15)
                horizontal_clusters = self.cluster_lines(lines, 'horizontal', tolerance=15)
                
                print(f"Found {len(vertical_clusters)} vertical and {len(horizontal_clusters)} horizontal line groups")
                
                if len(vertical_clusters) > 1 and len(horizontal_clusters) > 1:
                    print("Step 5: Creating parking spaces from lines...")
                    parking_spaces = self.create_parking_spaces_from_lines(
                        vertical_clusters, 
                        horizontal_clusters,
                        image.shape
                    )
                else:
                    print("Not enough lines detected, using grid method...")
                    parking_spaces = self.create_grid_spaces(image)
            else:
                print("Lines not clearly detected, using grid method...")
                parking_spaces = self.create_grid_spaces(image)
        else:
            parking_spaces = self.create_grid_spaces(image)
        
        print(f"Step 6: Created {len(parking_spaces)} parking spaces")
        
        # Check occupancy using polygon overlap and assign parking slots
        occupied_count = 0
        current_time = datetime.now()
        
        for space in parking_spaces:
            occupied = False
            assigned_vehicle = None
            
            for vehicle in vehicles:
                # Handle both tracked vehicles and traditional detections
                if isinstance(vehicle, Track):
                    bbox = vehicle.bbox
                    track_id = vehicle.track_id
                else:
                    bbox = vehicle['bbox']
                    track_id = None
                
                overlap = self.calculate_polygon_overlap(space['corners'], bbox)
                if overlap > 0.1:
                    occupied = True
                    assigned_vehicle = vehicle
                    
                    # Assign parking slot to tracked vehicle
                    if track_id is not None and self.tracking_enabled:
                        self.tracker.assign_parking_slot(track_id, space['id'], current_time)
                    
                    break
            
            space['occupied'] = occupied
            space['assigned_vehicle'] = assigned_vehicle
            if occupied:
                occupied_count += 1
        
        # Check for vehicles that left parking slots
        if self.tracking_enabled:
            for track in self.tracker.get_active_tracks():
                if track.parking_slot is not None:
                    # Check if vehicle is still in its assigned slot
                    still_in_slot = False
                    for space in parking_spaces:
                        if space['id'] == track.parking_slot:
                            overlap = self.calculate_polygon_overlap(space['corners'], track.bbox)
                            if overlap > 0.1:
                                still_in_slot = True
                                break
                    
                    if not still_in_slot:
                        self.tracker.remove_parking_slot(track.track_id, current_time)
            
            # Update vehicle status after parking assignments
            self.tracker._update_vehicle_status()
        
        # Visualize with polygons
        for space in parking_spaces:
            corners = space['corners']
            poly = np.array(corners, dtype=np.int32)
            color = (0, 0, 255) if space['occupied'] else (0, 255, 0)
            
            # Fill with transparency
            overlay = result_image.copy()
            cv2.fillPoly(overlay, [poly], color)
            result_image = cv2.addWeighted(overlay, 0.25, result_image, 0.75, 0)
            
            # Draw polygon outline
            cv2.polylines(result_image, [poly], True, color, 3)
            
            # Add label
            cx = int(np.mean([p[0] for p in corners]))
            cy = int(np.mean([p[1] for p in corners]))
            label = "OCCUPIED" if space['occupied'] else "FREE"
            cv2.putText(result_image, label, (cx - 30, cy),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Add vehicle ID if tracked
            if space['assigned_vehicle'] and isinstance(space['assigned_vehicle'], Track):
                vehicle_label = f"ID:{space['assigned_vehicle'].track_id}"
                cv2.putText(result_image, vehicle_label, (cx - 30, cy + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        # Draw vehicles with tracking information
        for vehicle in vehicles:
            if isinstance(vehicle, Track):
                x1, y1, x2, y2 = vehicle.bbox
                # Color based on new three-tier status
                if vehicle.status == 'parked':
                    color = (0, 255, 0)  # Green for parked
                elif vehicle.status == 'stopped':
                    color = (0, 0, 255)  # Red for stopped (not in slot)
                else:  # searching
                    color = (0, 255, 255)  # Yellow for searching/moving
                
                cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 2)
                
                # Add tracking info
                info_text = f"ID:{vehicle.track_id} {vehicle.status.upper()}"
                cv2.putText(result_image, info_text, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            else:
                x1, y1, x2, y2 = vehicle['bbox']
                cv2.rectangle(result_image, (x1, y1), (x2, y2), (255, 0, 0), 2)
        
        # Statistics
        stats = {
            'total': len(parking_spaces),
            'occupied': occupied_count,
            'free': len(parking_spaces) - occupied_count,
            'occupancy_rate': (occupied_count / len(parking_spaces) * 100) if parking_spaces else 0,
            'tracked_vehicles': len([v for v in vehicles if isinstance(v, Track)]),
            'parked_vehicles': len([v for v in vehicles if isinstance(v, Track) and v.status == 'parked']),
            'stopped_vehicles': len([v for v in vehicles if isinstance(v, Track) and v.status == 'stopped']),
            'searching_vehicles': len([v for v in vehicles if isinstance(v, Track) and v.status == 'searching'])
        }
        
        # Add overlay
        cv2.putText(result_image, 
                   f"Total: {stats['total']} | Free: {stats['free']} | Occupied: {stats['occupied']}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(result_image,
                   f"Occupancy Rate: {stats['occupancy_rate']:.1f}%",
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return result_image, stats, parking_spaces
    
    def get_tracking_info(self):
        """Get current tracking information"""
        if not self.tracking_enabled:
            return {}
        
        active_tracks = self.tracker.get_active_tracks()
        parking_events = self.tracker.get_parking_events()
        
        return {
            'active_tracks': len(active_tracks),
            'parking_events': len(parking_events),
            'tracks': [
                {
                    'track_id': track.track_id,
                    'status': track.status,
                    'parking_slot': track.parking_slot,
                    'entry_time': track.entry_time.isoformat() if track.entry_time else None,
                    'exit_time': track.exit_time.isoformat() if track.exit_time else None
                }
                for track in active_tracks
            ],
            'recent_events': parking_events[-10:] if parking_events else []  # Last 10 events
        }
    
    def save_tracking_data(self, filename='tracking_data.json'):
        """Save tracking data to file"""
        tracking_info = self.get_tracking_info()
        with open(filename, 'w') as f:
            json.dump(tracking_info, f, indent=2)
        print(f"Tracking data saved to {filename}")
    
    def create_grid_spaces(self, image, rows=2, cols=6):
        """Fallback grid-based method"""
        h, w = image.shape[:2]
        spaces = []
        
        # Define parking area
        x_start, x_end = int(w * 0.05), int(w * 0.95)
        y_start, y_end = int(h * 0.3), int(h * 0.85)
        
        space_width = (x_end - x_start) // cols
        space_height = (y_end - y_start) // rows
        
        for r in range(rows):
            for c in range(cols):
                x1 = x_start + c * space_width
                y1 = y_start + r * space_height
                x2 = x1 + space_width - 5
                y2 = y1 + space_height - 5
                
                spaces.append({
                    'id': r * cols + c,
                    'coords': (x1, y1, x2, y2),
                    'occupied': False
                })
        
        return spaces


def main():
    """Run advanced parking detection"""
    print("="*60)
    print("ADVANCED PARKING SPOT DETECTION SYSTEM")
    print("="*60)
    
    detector = AdvancedParkingDetector()
    
    input_path = 'test.jpg'
    result, stats, spaces = detector.process_full_pipeline(
        input_path,
        auto_detect=True
    )
    
    # Save output
    output_path = 'advanced_parking_detection.jpg'
    cv2.imwrite(output_path, result)
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Total Parking Spaces: {stats['total']}")
    print(f"Free Spaces: {stats['free']}")
    print(f"Occupied Spaces: {stats['occupied']}")
    print(f"Occupancy Rate: {stats['occupancy_rate']:.1f}%")
    
    # Display tracking information
    if detector.tracking_enabled:
        tracking_info = detector.get_tracking_info()
        print("\n" + "="*60)
        print("TRACKING INFORMATION")
        print("="*60)
        print(f"Active Tracked Vehicles: {tracking_info.get('active_tracks', 0)}")
        print(f"Parked Vehicles: {stats['parked_vehicles']}")
        print(f"Stopped Vehicles: {stats['stopped_vehicles']}")
        print(f"Searching Vehicles: {stats['searching_vehicles']}")
        print(f"Total Parking Events: {tracking_info.get('parking_events', 0)}")
        
        # Display active tracks
        if tracking_info.get('tracks'):
            print("\nActive Vehicle Tracks:")
            for track in tracking_info['tracks']:
                slot_info = f"Slot {track['parking_slot']}" if track['parking_slot'] else "No Slot"
                entry_info = f"Entry: {track['entry_time'][:19]}" if track['entry_time'] else "No Entry"
                print(f"  ID {track['track_id']}: {track['status'].upper()} | {slot_info} | {entry_info}")
        
        # Save tracking data
        detector.save_tracking_data('tracking_data.json')
    
    print("="*60)
    
    return output_path

if __name__ == "__main__":
    main()
