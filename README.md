# SignSight
### CNN-Based Traffic Sign Recognition and Driver Awareness Support

**SignSight** is an image-based traffic sign recognition application developed to support driver awareness and safer decision-making. It uses a Convolutional Neural Network (CNN) to classify an uploaded traffic sign image into one of 43 categories and presents relevant information about the recognised sign.

The project is motivated by driving conditions in which a traffic sign may be difficult for a driver to read from inside a vehicle. Examples include reduced visibility caused by heavy rain, fog, snow, poor lighting, or other environmental and situational factors. By providing a predicted sign category, a brief explanation, and a suggested driving response, SignSight aims to make traffic sign information easier to interpret.

The current implementation is an interactive prototype that processes an image explicitly uploaded by the user. It does not automatically capture the road ahead or detect signs from a live camera feed.

## Live Application
The interactive traffic sign classification model is deployed on Streamlit Community Cloud and can be accessed directly via the link below:

* **Web Application:** [SignSight Traffic Sign Classifier](https://signsight-7jsatq7drf9jldeubtuqky.streamlit.app/)


## Project objectives

- Apply deep learning to the task of traffic sign image classification.
- Present traffic sign information in a form that is understandable to a driver.
- Provide a concise explanation of the recognised sign and a practical suggested response.
- Explore how image-based recognition can contribute to driver awareness in visibility-challenged situations.

## Key features

- **Image-based input:** Upload a traffic sign image in JPG, JPEG, or PNG format.
- **43-class recognition:** Classify the uploaded image using a trained CNN model configured for 43 traffic sign categories.
- **Top-three predictions:** Display the three highest-scoring predicted categories with their model confidence percentages.
- **Sign interpretation:** Show an explanation of the highest-ranked predicted sign.
- **Suggested driving response:** Present a practical driving tip associated with the highest-ranked prediction.
- **Interactive interface:** Display the uploaded image and prediction results in a custom dark-themed Streamlit interface.

## Technology stack

| Area | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | TensorFlow, Keras |
| Web application | Streamlit |
| Numerical computation | NumPy |
| Image processing | Pillow (PIL) |
| Class-label configuration | JSON |
| Interface styling | Custom CSS and SVG |

## System workflow

1. **Image submission:** The user uploads an image containing a traffic sign.
2. **Image preparation:** The image is converted to RGB and resized to 48 × 48 pixels using bilinear interpolation.
3. **Normalization:** Pixel values are converted to `float32` and scaled to the range `[0, 1]`.
4. **Model inference:** The preprocessed image is passed to the trained CNN model, which produces scores for the 43 output classes.
5. **Prediction ranking:** The application identifies and displays the three classes with the highest predicted scores.
6. **Driver-oriented information:** For the highest-ranked prediction, the application displays a brief sign explanation and a suggested driving tip.

The preprocessing steps used during inference must remain consistent with those used to train the model.

## Project structure

```text
SignSight/
├── app.py
├── traffic_sign_cnn.keras
├── class_names.json
├── requirements.txt
├── README.md
└── .gitignore
```

### Core files

| File | Purpose |
|---|---|
| `app.py` | Streamlit application, image preprocessing, prediction flow, and result presentation |
| `traffic_sign_cnn.keras` | Trained CNN model used for inference |
| `class_names.json` | Class-index and traffic-sign label mapping |
| `requirements.txt` | Python package dependencies |
| `README.md` | Project documentation |

The model and class-label files are loaded from the same directory as `app.py`.

## Installation and execution

### Prerequisites

- Python installed on the system.
- The project source files, trained model, and class-label file.
- A Python environment with the dependencies listed below.

### 1. Clone the repository

```bash
git clone https://github.com/aditii-07/SignSight.git
cd SignSight
```

### 2. Create a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

The application uses the following Python packages:

```text
streamlit
tensorflow
numpy
Pillow
```

Install them with:

```bash
pip install -r requirements.txt
```

For a reproducible environment, use package versions compatible with the TensorFlow/Keras version used to save the model. Once the working environment has been verified, pin those versions in `requirements.txt`.

### 4. Verify the required model files

Ensure that both files are present in the project root, alongside `app.py`:

- `traffic_sign_cnn.keras`
- `class_names.json`

Both are required for the application to load and perform predictions.

### 5. Launch SignSight

```bash
streamlit run app.py
```

Streamlit will display a local application URL in the terminal, typically `http://localhost:8501`.

## Model and prediction details

- **Task:** Image classification.
- **Output categories:** 43 traffic sign classes.
- **Expected input dimensions:** 48 × 48 pixels.
- **Input colour format:** RGB.
- **Preprocessing:** Bilinear resizing, conversion to `float32`, and pixel normalization to `[0, 1]`.
- **Displayed results:** Three highest-scoring predicted classes.

The confidence percentages shown in the interface represent the model's predicted scores/probabilities for the classes. They should not be interpreted as a guarantee that a prediction is correct or as a calibrated measure of real-world reliability.

## Scope and limitations

SignSight is currently an **image-upload-based classification prototype**. Its intended application is to help a driver interpret a traffic sign when an image of that sign is available, including situations where visibility from the vehicle may be reduced.

The current implementation has the following limitations:

- **No live camera integration:** Images are uploaded by the user; the application does not continuously monitor the road ahead.
- **No object detection:** It does not locate traffic signs within a full road image, dashcam stream, or video.
- **No automatic visibility assessment:** It does not detect rain, fog, snow, glare, or determine whether a sign is difficult for the driver to see.
- **Single-image classification:** The current interface processes one uploaded image at a time.
- **Prediction uncertainty:** Incorrect classifications are possible, particularly with blurred, obscured, distant, damaged, or out-of-distribution signs.
- **Driving safety:** The suggested driving tip is informational. It is not a substitute for the actual road sign, official traffic regulations, driver judgement, or safe-driving practices.

Consequently, SignSight should be treated as an academic prototype and not as a certified driver-assistance system.

## Potential future enhancements

- Integrate a vehicle-mounted or mobile camera for image acquisition.
- Add traffic sign detection to identify sign regions in complete road scenes.
- Evaluate performance under rain, fog, snow, low-light, blur, and partial-occlusion conditions.
- Add temporal analysis to improve consistency across consecutive video frames.
- Evaluate the model using class-wise precision, recall, F1-score, and a confusion matrix.
- Assess prediction confidence and introduce an uncertainty-aware response for low-confidence results.
- Conduct usability and safety evaluations before considering any real-world driver-assistance application.

## Dataset acknowledgement

The application is configured for a 43-class traffic sign label set associated with the **German Traffic Sign Recognition Benchmark (GTSRB)** task. Consult the dataset's official documentation and terms when referencing or redistributing dataset material.

## Academic and safety note

This project explores the use of CNN-based image classification for traffic sign interpretation and driver awareness. It is intended for educational and experimental purposes. Its predictions and suggested responses should not be used as the sole basis for driving decisions.
