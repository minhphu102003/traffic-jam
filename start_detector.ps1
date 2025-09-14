# PowerShell script to start the Traffic Jam Detector

Write-Host "Starting Traffic Jam Detector..." -ForegroundColor Green
Write-Host "================================" -ForegroundColor Green

# Check if virtual environment exists
if (Test-Path ".\traffic_jam_venv") {
    Write-Host "Activating virtual environment..." -ForegroundColor Yellow
    
    # Activate the virtual environment
    .\traffic_jam_venv\Scripts\Activate.ps1
    
    Write-Host "Virtual environment activated." -ForegroundColor Green
} else {
    Write-Host "Virtual environment not found. Please create it first." -ForegroundColor Red
    exit 1
}

# Run the traffic jam detector
Write-Host "Running Traffic Jam Detector..." -ForegroundColor Yellow
python traffic_jam_detector.py --url "https://www.youtube.com/watch?v=ScKCy_2WA5Y"

Write-Host "Traffic Jam Detector finished." -ForegroundColor Green