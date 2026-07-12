# SANKET — Multimodal Behavioral Analysis Pipeline

A Multimodal AI Assistant for Investigative Interview Analysis.
Built for the AIML Hackathon Challenge — Aditya Engineering College.

## What it does
- Real-time face mesh with 478 landmarks (MediaPipe)
- Gaze tracking and aversion detection
- Head pose estimation (pitch/yaw/roll)
- Voice energy and pitch analysis
- Unified live dashboard combining all modalities
- Baseline calibration before analysis
- Session logging and summary

## Tech Stack
- Python 3.10+
- OpenCV
- MediaPipe 0.10.13
- PyAudio
- NumPy / SciPy

## Setup

### 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/SANKET.git
cd SANKET

### 2. Create virtual environment
python -m venv sanket_env
sanket_env\Scripts\activate

### 3. Install dependencies
pip install -r requirements.txt

### 4. Run
python sanket_combined.py

## Project Structure
| File | Description |
|------|-------------|
| test_face.py | Phase 1 - Basic camera test |
| test_mediapipe.py | Phase 2 - MediaPipe face mesh |
| test_gaze.py | Phase 3 - Gaze tracking |
| test_headpose.py | Phase 4 - Head pose |
| test_audio.py | Phase 5 - Audio pipeline |
| sanket_combined.py | Phase 6 - Full unified pipeline |

## Team
- Aditya Engineering College
- SolvEmpire AIML Batch
- Data Science Department

## Disclaimer
This system is ASSISTIVE — NOT EVIDENCE.
Outputs are probabilistic and not admissible as evidence.
The officer retains complete decision authority at every step.