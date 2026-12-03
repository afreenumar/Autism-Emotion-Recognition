# Autism Emotion Recognition (AER)

A machine learning-based web application that analyses facial expressions and classifies them into six categories: Anger, Fear, Joy, Sadness, Surprise and Natural.

The application uses MediaPipe for face detection and a trained ResNet18 model for emotion classification. It is built using Python and Streamlit, with real-time monitoring and federated learning integration.

## Features

- Image upload and webcam capture.
- Real-time facial-expression monitoring.
- Face detection with bounding-box visualisation.
- Emotion prediction with confidence scores.
- Federated learning integration using Flower.
- SQLite database for storing analysis history.
- Analytics dashboard and prediction history.
- CSV export of analysis records.
- Accessibility settings, including dark mode and high contrast.

## Tech Stack

- **Language:** Python
- **Frontend:** Streamlit
- **Deep Learning:** PyTorch, ResNet18
- **Face Detection:** MediaPipe
- **Image Processing:** OpenCV
- **Federated Learning:** Flower
- **Database:** SQLite
- **Datasets:** FER2013 and ASD Emotion Dataset

## Model Training

The project uses an ImageNet-pretrained ResNet18 model with transfer learning.

- Six emotion categories.
- 50% FER2013 and 50% ASD dataset contribution.
- BalancedBatchSampler for emotion distribution.
- Input image size: 48 × 48 pixels.

### Evaluation Results

| Dataset | Accuracy |
|---|---:|
| FER2013 Test | 48.75% |
| ASD Validation | 82.08% |

*These are intermediate development results. Further training and evaluation are planned.*

## Future Improvements

- Improve model accuracy and generalisation.
- Further explore federated model training.
- Evaluate performance across all emotion categories.
- Improve robustness under different lighting conditions.
- Explore deployment options.

## Disclaimer

AER is an academic research prototype for facial-expression classification. It does not detect or diagnose autism, and its predictions should not be considered a definitive representation of someone's emotions.
