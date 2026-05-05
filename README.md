# UI-PRMD Compensatory Movement Detection
## Bi-Directional LSTM and Real-Time Webcam Classification

### Overview
This project is designed for the field of physical rehabilitation, specifically focusing on stroke recovery. It provides an automated system to monitor and analyze physical exercises. The primary goal is to detect compensatory movements—unintentional posture shifts or "cheating" movements that patients often perform when their primary muscles are weak. By identifying these errors in real-time, the system helps ensure that exercises are performed correctly, which is critical for effective neuro-rehabilitation.

### Project Purpose
In stroke rehabilitation, the quality of movement is as important as the quantity. Patients often develop compensatory strategies to complete a task, such as leaning their torso to lift an arm. If these patterns are not corrected, they can lead to secondary injuries or limited recovery. This system uses computer vision and deep learning to act as a digital therapist, providing instant feedback on movement quality.

---

## Project Structure

The repository is organized into modules that handle the data lifecycle from raw input to live inference:

- **app.py**: The main entry point for the Streamlit web application.
- **preprocess.py**: Handles feature engineering by converting raw skeleton data into joint angles and velocities.
- **model.py**: Contains the Bi-Directional LSTM architecture used for temporal movement analysis.
- **train.py**: The script used to train the model on the UI-PRMD dataset.
- **webcam_inference.py**: A standalone script for real-time webcam analysis without the web interface.
- **requirements.txt**: A list of necessary Python libraries.
- **outputs/**: Storage for trained models, scalers, and performance reports.

---

## Installation and Setup

### Step 0: Environment Preparation
To run this project, you need a Python environment with the necessary dependencies. These include MediaPipe for body tracking, TensorFlow for the deep learning model, and OpenCV for the visual interface.

Run the following command to install all requirements:
```bash
pip install -r requirements.txt
```

### Step 1: Data Organization (For Training)
If you intend to train the model yourself, your data must be structured by exercise name, with separate subfolders for correct and incorrect movement samples:
- data/
  - Deep Squat/ (Correct/Incorrect)
  - Hurdle Step/ (Correct/Incorrect)
  - ...

---

## Starting the Project

There are two primary ways to run this system depending on your needs.

### 1. Launching the Web Application (Recommended)
The web application provides the most user-friendly experience, allowing you to upload recorded videos and see a live skeleton overlay as the AI analyzes the form.

To start the web interface, run:
```bash
streamlit run app.py
```
Once started, your browser should automatically open to the dashboard. If it does not, navigate to http://localhost:8501 in your web browser. From there, you can select an exercise, upload a video, and receive a detailed analysis report.

### 2. Running Standalone Webcam Inference
If you want to use your webcam for live, real-time feedback during an exercise session without using the web browser, use the standalone script:
```bash
python webcam_inference.py --model outputs/best_model.keras --scaler scaler.pkl --exercise "Deep Squat"
```

---

## Training the Analysis Model

If you wish to retrain the model on new data, use the training script to process your dataset and generate a new model file.

To start training:
```bash
python train.py --data_dir "path/to/your/data"
```

During training, the system will save the best version of the model and export a scaler.pkl file, which is required for all future inference (both web and webcam).

---

## Technical Methodology

### Why Bi-Directional LSTM?
Human movement is a sequence where the beginning of a motion is related to the end. A Bi-Directional Long Short-Term Memory (Bi-LSTM) network processes data in both forward and backward directions. This allows the model to have full context of a movement cycle, making it much more accurate at detecting "hitches" or "stumbles" in a patient's form.

### Feature Selection
The system calculates scale-invariant features to ensure accuracy regardless of camera distance:
- **Joint Angles**: Measures the specific range of motion for knees and elbows.
- **Velocities**: Captures the smoothness and speed of movement, which are key indicators of motor control in stroke survivors.

---

## Troubleshooting

- **Web App Not Loading**: Ensure Streamlit is installed correctly and that you are running the command from the root directory of the project.
- **No Prediction Visible**: Stand 2-3 meters away from the camera so that your entire body is visible from head to toe.
- **Slow Frame Rate**: Close other heavy applications. The AI models require significant processing power for real-time skeleton tracking.
