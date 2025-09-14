import cv2
import numpy as np
from ultralytics import YOLO
import yt_dlp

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

def get_youtube_stream_url(url):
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

def detect_vehicles(frame):
    """
    Detect vehicles in a frame using YOLOv8
    """
    # Run object detection
    results = model(frame)
    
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
                class_name = CLASS_NAMES[class_id]
                
                # Only keep vehicle detections
                if class_name in VEHICLE_CLASSES:
                    detections.append({
                        'bbox': (x1, y1, x2, y2),
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': class_name
                    })
    
    return detections

def draw_detections(frame, detections):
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

def process_youtube_video_with_detection(url):
    """
    Process YouTube video stream and detect vehicles using YOLOv8
    """
    print(f"Attempting to process YouTube video: {url}")
    
    # Get the direct stream URL
    stream_url = get_youtube_stream_url(url)
    
    if stream_url is None:
        print("Failed to get stream URL. Please check the video URL or try a different video.")
        return
    
    print("Successfully extracted stream URL. Opening video capture...")
    
    # Create OpenCV video capture
    cap = cv2.VideoCapture(stream_url)
    
    # Check if video capture is opened successfully
    if not cap.isOpened():
        print("Error: Could not open video stream")
        return
    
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
            detections = detect_vehicles(frame)
            
            # Draw detections on the frame
            frame = draw_detections(frame, detections)
            
            # Display vehicle count
            vehicle_count = len(detections)
            cv2.putText(frame, f"Vehicles: {vehicle_count}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # Display frame info
        if frame_count % 30 == 0:  # Print every 30 frames
            print(f"Processing frame {frame_count}")
        
        # Display the frame
        cv2.imshow('Vehicle Detection - YouTube Stream', frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Example YouTube URLs for traffic videos
    youtube_urls = [
        "https://www.youtube.com/watch?v=xCNRP131kNY",  # Traffic video example
        "https://www.youtube.com/watch?v=muijHPW82vI",  # Another traffic video
        "https://www.youtube.com/watch?v=AcndFyZebdc"   # Fallback (this is a test video)
    ]
    
    print("Starting vehicle detection on YouTube video...")
    
    # Try each URL until one works
    for url in youtube_urls:
        print(f"\nTrying URL: {url}")
        try:
            process_youtube_video_with_detection(url)
            break  # If successful, exit the loop
        except Exception as e:
            print(f"Failed with URL {url}: {e}")
            continue
    
    print("Vehicle detection completed.")