\# Hand Gesture Virtual Mouse Control



A computer vision-based virtual mouse control system using \*\*MediaPipe Hands\*\* and \*\*OpenCV\*\*. Control your system cursor, perform left/right clicks, and drag-and-drop objects using intuitive hand gestures.



\## 📌 Features

\- \*\*Cursor Tracking\*\*: Smooth mouse movement using index finger tip coordinates with exponential moving average smoothing.

\- \*\*Pinch Gestures\*\*: 

&#x20; - \*\*Thumb + Index Pinch\*\*: Left click

&#x20; - \*\*Index + Middle Pinch\*\*: Right click.

\- \*\*Pause / Resume\*\*: Dynamic gesture to toggle tracking on/off.

\- \*\*Auto-Calibration\*\*: Built-in 2.5-second dynamic calibration step to adjust pinch sensitivity to your hand size and distance.



\## 🛠️ Requirements \& Installation



1\. \*\*Python Version\*\*: Python 3.8+

2\. \*\*Install Dependencies\*\*:

&#x20;  ```bash

&#x20;  pip install -r requirements.txt



```



\## 🚀 Usage



Run the virtual mouse script:



```bash

python "Gesture mouse.py"



```



\### Controls \& Gestures



\* \*\*Calibrate\*\*: Follow on-screen instructions during launch (open hand, then pinch thumb and index). Press `s` to skip.

\* \*\*Move Cursor\*\*: Point with your index finger.

\* \*\*Left Click / Drag\*\*: Pinch Thumb and Index finger together.

\* \*\*Right Click\*\*: Bring Index and Middle fingertips together.

\* \*\*Pause Tracking\*\*: Hold dynamic stop gesture (Thumb, Index, Middle extended; Ring and Pinky folded).

\* \*\*Quit\*\*: Press `q` to exit.



\## ⚙️ Dependencies



\* `opencv-python`: Camera capture and visualization.

\* `mediapipe`: Hand landmarks estimation.

\* `pynput`: Cross-platform mouse automation.

\* `numpy`: Array and interpolation operations.



## 🎬 Project Demo

You can watch the full demonstration video on [LinkedIn](https://www.linkedin.com/feed/update/urn:li:activity:7497021431457808385/).
