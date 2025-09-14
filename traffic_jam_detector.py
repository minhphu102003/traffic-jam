#!/usr/bin/env python3
"""
Traffic Jam Detector
A real-time traffic congestion detection system using AI and YouTube video streams
"""

import cv2
import numpy as np
from ultralytics import YOLO
import yt_dlp
import argparse
import sys

# Load the pre-trained YOLOv8 model
# Using the nano model for faster inference
model = YOLO('yolov8n.pt')

# COCO dataset class names
CLASS_NAMES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
    'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# Vehicle classes in COCO dataset
VEHICLE_CLASSES = ['car', 'motorcycle', 'bus', 'truck']

class TrafficJamDetector:
    def __init__(self, model_path='yolov8n.pt'):
        """
        Initialize the Traffic Jam Detector
        """
        self.model = YOLO(model_path)
        self.vehicle_classes = VEHICLE_CLASSES
        self.class_names = CLASS_NAMES
        
        # Traffic density thresholds
        self.low_density_threshold = 10
        self.medium_density_threshold = 20
        self.high_density_threshold = 30
        
    def get_youtube_stream_url(self, url):
        """
        Get the direct stream URL of a YouTube video using yt-dlp
        """
        ydl_opts = {
            'format': 'best[height<=720]',  # Get best quality up to 720p
            'quiet': True,
        }
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info_dict = ydl.extract_info(url, download=False)
                return info_dict['url']
        except Exception as e:
            print(f"Error extracting video URL: {e}")
            return None
    
    def detect_vehicles(self, frame):
        """
        Detect vehicles in a frame using YOLOv8
        """
        # Run object detection
        results = self.model(frame)
        
        # Extract bounding boxes, class IDs, and confidence scores
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    class_name = self.class_names[class_id]
                    
                    # Only keep vehicle detections
                    if class_name in self.vehicle_classes:
                        detections.append({
                            'bbox': (x1, y1, x2, y2),
                            'confidence': confidence,
                            'class_id': class_id,
                            'class_name': class_name
                        })
        
        return detections
    
    def calculate_traffic_density(self, detections, frame_width, frame_height):
        """
        Calculate traffic density based on number of vehicles and frame size
        """
        vehicle_count = len(detections)
        frame_area = frame_width * frame_height
        density = vehicle_count / (frame_area / 10000)  # Normalize by 10000 pixels
        
        return vehicle_count, density
    
    def get_traffic_condition(self, vehicle_count, density):
        """
        Determine traffic condition based on vehicle count and density
        """
        if vehicle_count >= self.high_density_threshold or density > 5.0:
            return "HEAVY TRAFFIC JAM", (0, 0, 255)  # Red
        elif vehicle_count >= self.medium_density_threshold or density > 3.0:
            return "MODERATE TRAFFIC", (0, 165, 255)  # Orange
        elif vehicle_count >= self.low_density_threshold or density > 1.5:
            return "LIGHT TRAFFIC", (0, 255, 255)  # Yellow
        else:
            return "FREE FLOW", (0, 255, 0)  # Green
    
    def draw_detections(self, frame, detections):
        """
        Draw bounding boxes and labels on the frame
        """
        for detection in detections:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            class_name = detection['class_name']
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name}: {confidence:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame
    
    def process_video_stream(self, url):
        """
        Process YouTube video stream and detect traffic jams
        """
        print(f"Attempting to process YouTube video: {url}")
        
        # Get the direct stream URL
        stream_url = self.get_youtube_stream_url(url)
        
        if stream_url is None:
            print("Failed to get stream URL. Please check the video URL or try a different video.")
            return False
        
        print("Successfully extracted stream URL. Opening video capture...")
        
        # Create OpenCV video capture
        cap = cv2.VideoCapture(stream_url)
        
        # Check if video capture is opened successfully
        if not cap.isOpened():
            print("Error: Could not open video stream")
            return False
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Video Properties - FPS: {fps}, Width: {width}, Height: {height}")
        
        # Process video frames
        frame_count = 0
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("End of video stream or read error")
                break
                
            frame_count += 1
            
            # Perform vehicle detection every 5 frames for performance
            if frame_count % 5 == 0:
                # Detect vehicles in the frame
                detections = self.detect_vehicles(frame)
                
                # Calculate traffic density
                vehicle_count, density = self.calculate_traffic_density(detections, width, height)
                
                # Determine traffic condition
                traffic_condition, color = self.get_traffic_condition(vehicle_count, density)
                
                # Draw detections on the frame
                frame = self.draw_detections(frame, detections)
                
                # Display information on frame
                cv2.putText(frame, f"Vehicles: {vehicle_count}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f"Density: {density:.2f}", (10, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, f"Status: {traffic_condition}", (10, 110), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            
            # Display frame info
            if frame_count % 30 == 0:  # Print every 30 frames
                print(f"Processing frame {frame_count}")
            
            # Display the frame
            cv2.imshow('Traffic Jam Detector - YouTube Stream', frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()
        return True

def main():
    """
    Main entry point for the Traffic Jam Detector
    """
    parser = argparse.ArgumentParser(description='Traffic Jam Detector - Real-time traffic congestion detection using AI')
    parser.add_argument('--url', type=str, 
                        default='https://www.youtube.com/watch?v=ScKCy_2WA5Y',
                        help='YouTube video URL for traffic analysis')
    parser.add_argument('--model', type=str, 
                        default='yolov8n.pt',
                        help='YOLOv8 model path')
    
    args = parser.parse_args()
    
    print("Starting Traffic Jam Detector...")
    print(f"Using model: {args.model}")
    print(f"Processing video: {args.url}")
    
    # Initialize detector
    detector = TrafficJamDetector(model_path=args.model)
    
    # Process video stream
    success = detector.process_video_stream(args.url)
    
    if success:
        print("Traffic jam detection completed successfully.")
    else:
        print("Traffic jam detection failed.")
        sys.exit(1)

if __name__ == "__main__":
    main()