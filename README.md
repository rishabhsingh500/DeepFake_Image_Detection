# Deepfake Detection using ResNet50

[![Live Demo](https://img.shields.io/badge/🌐_Live_Demo-GitHub_Pages-6c5ce7?style=for-the-badge)](https://rishabhsingh500.github.io/DeepFake_Image_Detection/)
[![GitHub](https://img.shields.io/badge/GitHub-Source_Code-181717?style=for-the-badge&logo=github)](https://github.com/rishabhsingh500/DeepFake_Image_Detection)

A deep learning-based system for detecting deepfake images using a fine-tuned ResNet50 model with PyTorch. This project implements a binary classifier to distinguish between real and AI-generated/manipulated face images.

## Features

- **Pre-trained ResNet50 backbone** with custom classifier head
- **Data augmentation** for improved generalization
- **Class balancing** with weighted loss function
- **Comprehensive evaluation** with confusion matrix, classification report, and ROC curve
- **Model interpretability** using Grad-CAM visualizations
- **Automatic model saving/loading** functionality
- **GPU acceleration** support with CUDA
- **Progress tracking** with tqdm progress bars

## Requirements

```bash
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.21.0
matplotlib>=3.3.0
seaborn>=0.11.0
pandas>=1.3.0
Pillow>=8.0.0
scikit-learn>=0.24.0
tqdm>=4.62.0
pytorch-grad-cam>=1.4.0
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/rishabhsingh500/DeepFake_Image_Detection.git
cd DeepFake_Image_Detection
```

2. Install the required packages:
```bash
pip install -r requirements.txt
```

3. Install PyTorch with CUDA support (recommended):
```bash
# For CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Dataset Structure

Organize your dataset in the following structure:
```
ml/
├── real_and_fake_face/
│   ├── training_real/     # Real face images
│   └── training_fake/     # Fake/deepfake images
└── deepfake_detector_resnet50.pth  # Saved model (generated after training)
```

## Usage

### Basic Training and Evaluation

```python
python deepfake_detection.py
```

The script will:
1. Check for an existing trained model
2. If no model exists, start training from scratch
3. Evaluate the model on validation set
4. Generate visualizations and metrics
5. Test on a sample image

### Custom Prediction

```python
from deepfake_detection import predict, load_model, DeepfakeDetector

# Load trained model
model = DeepfakeDetector().to(device)
model = load_model(model, 'deepfake_detector_resnet50.pth')

# Make prediction
prediction, confidence = predict(model, 'path/to/your/image.jpg')
```

### Grad-CAM Visualization

```python
from deepfake_detection import apply_grad_cam

# Generate interpretability heatmap
apply_grad_cam(model, 'path/to/your/image.jpg')
```

## Model Architecture

The model uses a ResNet50 backbone pre-trained on ImageNet with a custom classifier:

```
ResNet50 (pre-trained) → Custom Classifier
                        ├── Dropout(0.5)
                        ├── Linear(2048 → 512)
                        ├── ReLU + Dropout(0.5)
                        ├── Linear(512 → 128)
                        ├── ReLU + Dropout(0.25)
                        └── Linear(128 → 2)
```

## Training Configuration

- **Optimizer**: Adam with learning rate 0.0001 and weight decay 1e-5
- **Loss Function**: Cross-entropy with class weights for imbalanced datasets
- **Scheduler**: ReduceLROnPlateau with factor 0.1 and patience 5
- **Batch Size**: 32
- **Default Epochs**: 10
- **Image Size**: 224×224 pixels
- **Data Split**: 80% training, 20% validation

## Data Augmentation

Training images undergo several augmentations:
- Random horizontal flips (50% probability)
- Random rotation (±20 degrees)
- Color jitter (brightness, contrast, saturation, hue)
- ImageNet normalization

## Output Files

The script generates several output files:
- `deepfake_detector_resnet50.pth` - Trained model weights
- `training_history.png` - Loss and accuracy curves
- `confusion_matrix.png` - Confusion matrix heatmap
- `roc_curve.png` - ROC curve with AUC score
- `predictions_visualization.png` - Sample predictions
- `grad_cam.png` - Grad-CAM interpretability visualization

## Performance Metrics

The model is evaluated using:
- **Accuracy**: Overall classification accuracy
- **Precision & Recall**: Per-class performance metrics
- **F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area under the receiver operating characteristic curve
- **Confusion Matrix**: Detailed classification breakdown

## Hardware Requirements

- **Recommended**: NVIDIA GPU with CUDA support (8GB+ VRAM)
- **Minimum**: 16GB RAM for CPU training (significantly slower)
- **Storage**: 2GB+ free space for dataset and model files

## Tips for Better Performance

1. **Dataset Quality**: Ensure high-quality, diverse training images
2. **Data Balance**: Maintain roughly equal numbers of real and fake images
3. **Preprocessing**: Verify image formats and remove corrupted files
4. **Hyperparameter Tuning**: Experiment with learning rates and batch sizes
5. **Transfer Learning**: Consider fine-tuning on domain-specific data

## Common Issues and Solutions

### CUDA Out of Memory
```python
# Reduce batch size
batch_size = 16  # or 8

# Enable gradient checkpointing (if available)
torch.cuda.empty_cache()
```

### Model Not Learning
- Check data labels are correct (0 for fake, 1 for real)
- Verify dataset paths are correct
- Ensure sufficient training data (1000+ images per class recommended)

### Poor Generalization
- Add more data augmentation
- Increase dropout rates
- Reduce model complexity
- Use early stopping

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- ResNet50 architecture from [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- Grad-CAM implementation from [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam)
- Dataset preprocessing inspired by various deepfake detection research papers

