# AirControl – Gesture-Based Laptop Controller

AirControl is a Python-based hand gesture recognition system that allows users to control laptop applications using webcam-based finger movements.

## Features

- Real-time hand detection using MediaPipe.
- Webcam-based gesture recognition.
- Index finger movement tracking.
- Switch between Windows applications using hand gestures.
- Next application using rightward finger movement.
- Previous application using leftward finger movement.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- PyAutoGUI

## Requirements

- Windows 10/11
- Python 3.10 or a compatible version supported by your MediaPipe installation.
- Built-in or external webcam.

## Installation

1. Clone this repository:

   ```bash
   git clone YOUR_REPOSITORY_URL
   ```

2. Navigate into the project:

   ```bash
   cd AirControl
   ```

3. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Activate it:

   ```bash
   .venv\Scripts\activate
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Run the application:

   ```bash
   python main.py
   ```

## Usage

- Show your hand in front of the webcam.
- Keep your palm steady.
- Move your index finger horizontally.
- Move right to switch to the next application.
- Move left to switch to the previous application.
- Press Q or ESC to exit.

## Project Status

Working prototype – further improvements and gesture controls planned.

## Author

B.Tech – Computer Science and Engineering