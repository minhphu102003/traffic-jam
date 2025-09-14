import cv2
import numpy as np
import yt_dlp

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

def process_youtube_video(url):
    """
    Process YouTube video stream using OpenCV and yt-dlp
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
        
        # Display frame info
        if frame_count % 30 == 0:  # Print every 30 frames
            print(f"Processing frame {frame_count}")
        
        # Display the frame
        cv2.imshow('YouTube Video Stream', frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Example YouTube URLs for traffic videos
    # You can replace this with any traffic-related YouTube video URL
    youtube_urls = [
        "https://www.youtube.com/watch?v=xCNRP131kNY",  # Traffic video example
        "https://www.youtube.com/watch?v=muijHPW82vI",  # Another traffic video
        "https://www.youtube.com/watch?v=AcndFyZebdc"   # Fallback (this is a test video)
    ]
    
    print("Starting YouTube video processing...")
    
    # Try each URL until one works
    for url in youtube_urls:
        print(f"\nTrying URL: {url}")
        try:
            process_youtube_video(url)
            break  # If successful, exit the loop
        except Exception as e:
            print(f"Failed with URL {url}: {e}")
            continue
    
    print("Video processing completed.")