# Traffic Jam Detector

A real-time traffic congestion detection system using AI and YouTube video streams.

## Features

- Real-time vehicle detection using YOLOv8
- Traffic density calculation
- Traffic jam detection and classification
- YouTube video stream processing
- Visual display of detection results

## Requirements

- Python 3.8 or higher
- [uv](https://github.com/astral-sh/uv) (recommended for dependency management)

## Installation

1. Clone or download this repository
2. Create a virtual environment using uv:
   ```bash
   uv venv
   ```
3. Activate the virtual environment:
   - On Windows (PowerShell):
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   - On Windows (Command Prompt):
     ```cmd
     .venv\Scripts\activate.bat
     ```
4. Install the required packages using uv:
   ```bash
   uv sync
   ```

## Alternative Installation (without uv)

If you don't have uv installed, you can use pip:

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   ```
2. Activate the virtual environment:
   - On Windows (PowerShell):
     ```powershell
     .venv\Scripts\Activate.ps1
     ```
   - On Windows (Command Prompt):
     ```cmd
     .venv\Scripts\activate.bat
     ```
3. Install the required packages:
   ```bash
   pip install -e .
   ```

## Usage

### Command Line

```bash
traffic-jam-detector --url "YOUTUBE_VIDEO_URL"
```

Example:

```bash
traffic-jam-detector --url "https://www.youtube.com/watch?v=ScKCy_2WA5Y"
```

Or directly with Python:

```bash
python traffic_jam_detector.py --url "https://www.youtube.com/watch?v=ScKCy_2WA5Y"
```

### Options

- `--url`: YouTube video URL for traffic analysis (default: a sample traffic video)
- `--model`: YOLOv8 model path (default: yolov8n.pt)

### Using the Scripts

- On Windows, you can also run the PowerShell script:

  ```powershell
  .\start_detector.ps1
  ```

- Or the batch file (follow the instructions):
  ```cmd
  start_detector.bat
  ```

## How It Works

1. The system fetches a YouTube video stream using yt-dlp
2. It processes the video frame by frame using OpenCV
3. YOLOv8 detects vehicles in each frame
4. Traffic density is calculated based on vehicle count and frame size
5. Traffic conditions are classified as:
   - FREE FLOW (Green)
   - LIGHT TRAFFIC (Yellow)
   - MODERATE TRAFFIC (Orange)
   - HEAVY TRAFFIC JAM (Red)
6. Results are displayed in real-time

## Controls

- Press 'q' to quit the application

## Customization

You can adjust the traffic density thresholds in the `TrafficJamDetector` class:

- `low_density_threshold`: Threshold for light traffic
- `medium_density_threshold`: Threshold for moderate traffic
- `high_density_threshold`: Threshold for heavy traffic

## License

This project is for educational purposes only.
