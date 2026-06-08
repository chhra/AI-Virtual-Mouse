# AI Virtual Mouse

An interactive computer vision pipeline built in Python that tracks hand landmarks via a webcam, enabling hands-free cursor navigation and click gestures.

##  How It Works
- **Moving Mode:** When only the index finger is up, the cursor moves dynamically within a custom-bound screen region.
- **Clicking Mode:** When both the index and middle fingers are raised and brought close together, a hardware left-click is registered.

##  Tech Stack
- Python 3.x
- OpenCV (Frames processing)
- MediaPipe (Hand tracking infrastructure)
- AutoPy (OS cursor control automation)
- NumPy (Coordinate interpolation)

##  Setup Instructions
1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies: `pip install -r requirements.txt`
4. Run the script: `python AiVirtualMouse.py`
