# 🔬 Malaria Detection using Deep Learning - Transfer Learning Edition

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-success)

A deep learning project that uses **ResNet18 Transfer Learning** to detect malaria parasites in blood cell images. Achieves **97%+ accuracy** with significantly reduced false negatives - critical for medical applications. Includes an interactive Streamlit web interface for real-time predictions.

## 🎯 Project Overview

### Why This Matters
- **Global Impact**: Malaria affects 200+ million people annually
- **AI Solution**: Enables rapid, low-cost diagnostics in resource-limited areas
- **Medical Priority**: Minimizing false negatives (missed infections) is critical
- **Real-World Application**: Can be deployed for field clinics and telemedicine

### Key Features
- ✅ **ResNet18 Transfer Learning** - Pretrained on ImageNet for superior feature extraction
- ✅ **Aggressive Data Augmentation** - Rotation, blur, perspective, color jitter
- ✅ **Reduced False Negatives** - Critical for medical applications
- ✅ GPU-accelerated training with mixed precision (AMP)
- ✅ Interactive Streamlit web interface
- ✅ Comprehensive evaluation metrics and visualizations
- ✅ High accuracy (**97%+**) on real medical imaging data

### Two Notebooks Included
1. **`MalariaDetect_TransferLearning.ipynb`** - 🌟 **Primary** - ResNet18 with Transfer Learning
2. **`MalariaDetect.ipynb`** - Baseline custom CNN with CBAM attention (for comparison)

---

## 📊 Dataset

- **Source**: [NIH Malaria Cell Images Dataset](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria)
- **Size**: ~27,560 images
- **Classes**: 
  - Parasitized (infected): ~13,780 images
  - Uninfected (healthy): ~13,780 images
- **Format**: PNG images (resized to 224x224 for ResNet18)
- **Type**: Giemsa-stained thin blood smear microscopy images

### Dataset Structure
```
Dataset/
├── Parasitized/
│   ├── C100P61ThinF_IMG_20150918_144104_cell_162.png
│   ├── C100P61ThinF_IMG_20150918_144104_cell_163.png
│   └── ...
└── Uninfected/
    ├── C1_thinF_IMG_20150604_104722_cell_9.png
    ├── C1_thinF_IMG_20150604_104722_cell_10.png
    └── ...
```

---

## 🏗️ Model Architecture

### 🌟 Primary Model: ResNet18 with Transfer Learning

```
Input (224x224x3)
    ↓
[ResNet18 Backbone] - Pretrained on ImageNet (1.2M images)
    ↓ (512 features)
[Dropout (0.5)]
    ↓
[Dense Layer 1] → 256 units → ReLU
    ↓
[Dropout (0.3)]
    ↓
[Dense Layer 2] → 1 unit → Sigmoid
    ↓
Output (Probability: 0=Uninfected, 1=Parasitized)
```

### Why Transfer Learning?

**Problem with Custom CNN**:
- Diagnostic analysis showed 90%+ of false negatives had probability < 0.1
- Model was "confidently wrong" on difficult cases
- No threshold optimization could fix predictions near 0.01

**Solution - Transfer Learning Benefits**:
- ✅ ResNet18 pretrained on 1.2M ImageNet images
- ✅ Already knows how to extract edges, textures, shapes
- ✅ Better generalization to difficult cases
- ✅ Significantly reduced false negatives

### Model Comparison

| Feature | Custom CNN (CBAM) | ResNet18 (Transfer Learning) |
|---------|-------------------|------------------------------|
| **Parameters** | ~1.5M | ~11.7M |
| **Input Size** | 128x128 | 224x224 |
| **Pretrained** | No | ImageNet |
| **Expected Accuracy** | ~96% | ~97%+ |
| **False Negatives** | ~70-74 | Much Lower |
| **Recommended** | Baseline | ✅ **Primary** |

---

## 🚀 Advanced Techniques Used

### 1. Aggressive Data Augmentation
```python
transforms.Compose([
    transforms.RandomRotation(45),           # Wide rotation range
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomVerticalFlip(0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, 
                           saturation=0.3, hue=0.1),
    transforms.GaussianBlur(kernel_size=3),  # Noise robustness
    transforms.RandomPerspective(distortion_scale=0.2),
])
```

### 2. Training Configuration
- **Epochs**: 35 with early stopping (patience=8)
- **Batch Size**: 32
- **Optimizer**: Adam (lr=0.0001)
- **Scheduler**: ReduceLROnPlateau (factor=0.5, patience=5)
- **ImageNet Normalization**: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
- **Parallel Data Loading**: Multi-worker data loading
- **Pin Memory**: Faster CPU→GPU data transfer
- **Gradient Scaling**: Prevents underflow in float16

### 3. Regularization
- **Dropout**: 0.5 and 0.3 rates in classifier head
- **Weight Decay**: L2 regularization (1e-4)
- **Early Stopping**: Patience of 8 epochs

---

## 📈 Performance Metrics

### Expected Results (ResNet18 Transfer Learning)

| Metric | Score |
|--------|-------|
| **Accuracy** | 97%+ |
| **Precision** | 97%+ |
| **Recall** | 97%+ |
| **F1-Score** | 97%+ |
| **ROC-AUC** | 0.98+ |

### Key Medical Insights
- **Reduced False Negatives**: Critical for medical applications
- **High Recall**: Successfully detects most infections
- **Balanced Performance**: Good precision maintains low false positive rate

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- Kaggle account (recommended) or Google Colab

### Option 1: Kaggle Notebooks (Recommended)

1. **Create a new Kaggle Notebook**
   - Go to [Kaggle Notebooks](https://www.kaggle.com/code)
   - Click "New Notebook"

2. **Add the dataset**
   - Click "+ Add data" → Search "malaria cell images"
   - Add the NIH Malaria dataset

3. **Upload the notebook**
   - Upload `MalariaDetect_TransferLearning.ipynb`
   - Enable GPU: Settings → Accelerator → GPU T4 x2

4. **Run all cells** ▶️

### Option 2: Local Setup

1. **Clone the repository**
```bash
git clone https://github.com/farhat-zenim/malaria-detection.git
cd malaria-detection
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Download dataset**
   - Download from [Kaggle](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria)
   - Extract to `Dataset/` folder

---

## 📝 Usage

### Training the Model

**On Kaggle (Recommended):**
```python
# Run all cells in MalariaDetect_TransferLearning.ipynb
# Model will be saved to /kaggle/working/
```

**Locally:**
```python
# Adjust DATASET_PATH in notebook to local directory
# Run notebook with GPU support
```

### Using the Streamlit Interface

1. **Install Streamlit**
```bash
pip install streamlit
```

2. **Run the app**
```bash
streamlit run streamlit_app.py
```

3. **Access in browser**
   - Open `http://localhost:8501`
   - Select model type (ResNet18 recommended)
   - Upload a blood cell image
   - Get instant prediction with confidence score

### Making Predictions

```python
import torch
from torchvision import transforms, models
from PIL import Image

# Create ResNet18 model
def create_resnet18_model():
    model = models.resnet18(pretrained=False)
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.5),
        torch.nn.Linear(512, 256),
        torch.nn.ReLU(inplace=True),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(256, 1),
        torch.nn.Sigmoid()
    )
    return model

# Load model
model = create_resnet18_model()
checkpoint = torch.load('malaria_resnet18.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# ImageNet normalization (required for ResNet18)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])

image = Image.open('cell_image.png').convert('RGB')
image_tensor = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(image_tensor)
    probability = output.item()
    prediction = "Parasitized" if probability > 0.5 else "Uninfected"
    print(f"{prediction}: {probability*100:.2f}% confidence")
    print(f"Prediction: {prediction} (Confidence: {probability*100:.2f}%)")
```

---

## 📂 Project Structure

```
malaria-detection/
│
├── MalariaDetect_TransferLearning.ipynb  # 🌟 Primary notebook (ResNet18)
├── MalariaDetect.ipynb                    # Baseline CNN notebook
├── streamlit_app.py                       # Streamlit web interface
├── requirements.txt                       # Python dependencies
├── README.md                              # Project documentation
├── PROJECT_EXPLANATION.md                 # Detailed project explanation
│
├── Dataset/                     # Dataset folder
│   ├── Parasitized/            # Infected cell images (~13,780)
│   └── Uninfected/             # Healthy cell images (~13,780)
│
└── Best models/                 # Saved model checkpoints
    └── malaria_resnet18.pth    # Best ResNet18 model
```

---

## 🧪 Training Process

### Step-by-Step Workflow (12 Steps)

1. **Environment Setup** - Kaggle/local detection, GPU check
2. **Import Libraries** - PyTorch, torchvision, sklearn
3. **Explore Dataset** - Class distribution, sample visualization
4. **Custom Dataset Class** - Efficient image loading
5. **Aggressive Augmentation** - Rotation, blur, perspective
6. **Data Loaders** - Train/val/test split (80/10/10)
7. **ResNet18 Model** - Transfer learning architecture
8. **Training Config** - Optimizer, scheduler, loss function
9. **Training Loop** - Mixed precision, early stopping
10. **Visualization** - Training curves, metrics
11. **Evaluation** - Confusion matrix, ROC, metrics
12. **Save Model** - Export for deployment

### Training Configuration

```python
# Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 0.0001
NUM_EPOCHS = 35
IMG_SIZE = 224
EARLY_STOP_PATIENCE = 8

# Optimizer
optimizer = Adam(lr=0.0001, weight_decay=1e-4)

# Scheduler
scheduler = ReduceLROnPlateau(patience=5, factor=0.5)

# Loss
criterion = BCEWithLogitsLoss()

# ImageNet Normalization
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]
```

### Training Time
- **Kaggle (GPU T4 x2)**: ~40-50 minutes for 35 epochs
- **Google Colab (GPU)**: ~40-50 minutes
- **Local GPU (RTX 3080)**: ~30-40 minutes

---

## 📊 Results & Visualizations

### Expected Training Curves
- Smooth decrease in loss for both train and validation
- Accuracy converging to 97%+
- Early stopping triggered around epoch 25-30

### Evaluation Metrics
- Confusion matrix showing reduced false negatives
- ROC-AUC > 0.98
- High recall (sensitivity) - critical for medical use

---

## 🌟 Key Learnings

### Technical Skills
- ✅ PyTorch implementation of custom CNNs
- ✅ Attention mechanisms (CBAM)
- ✅ Data augmentation strategies
- ✅ GPU optimization techniques
- ✅ Mixed precision training
- ✅ Model evaluation and interpretation
- ✅ Web application deployment (Streamlit)

### Deep Learning Concepts
- ✅ Convolutional neural networks
- ✅ **Transfer Learning** - Pretrained ImageNet weights
- ✅ Regularization techniques (Dropout, Weight Decay)
- ✅ Learning rate scheduling
- ✅ Medical imaging specifics
- ✅ False negative minimization for medical safety

### Best Practices
- ✅ Reproducible experiments (seed setting)
- ✅ Proper train/val/test splitting (80/10/10)
- ✅ Early stopping to prevent overfitting
- ✅ Comprehensive evaluation metrics
- ✅ Documentation and code organization

---

## 🚀 Future Improvements

### Model Enhancements
- [ ] Try EfficientNet or Vision Transformers
- [ ] Implement ensemble methods
- [ ] Add Grad-CAM for explainability
- [ ] Fine-tune more layers of ResNet

### Data Improvements
- [ ] Collect more diverse data (different labs, staining)
- [ ] Implement active learning for difficult cases
- [ ] Add data quality checks

### Deployment
- [ ] Containerize with Docker
- [ ] Deploy on cloud (AWS, GCP, Azure)
- [ ] Create mobile app (TensorFlow Lite)
- [ ] Add API endpoints (FastAPI)

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch** (`git checkout -b feature/AmazingFeature`)
3. **Commit changes** (`git commit -m 'Add AmazingFeature'`)
4. **Push to branch** (`git push origin feature/AmazingFeature`)
5. **Open a Pull Request**

### Areas for Contribution
- Code optimization
- Documentation improvements
- New features
- Bug fixes
- Testing
- UI/UX enhancements

---

## ⚠️ Important Disclaimers

- This tool is for **educational and research purposes only**
- Not FDA-approved or clinically validated
- Should not replace professional medical diagnosis
- Always consult qualified healthcare providers
- Model performance may vary with different imaging conditions
- Requires expert validation before clinical use

---

## 📚 References

1. **Dataset**: Rajaraman, S., Antani, S. K., et al. (2018). Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images. *PeerJ*, 6, e4568.

2. **CBAM**: Woo, S., Park, J., Lee, J. Y., & Kweon, I. S. (2018). CBAM: Convolutional block attention module. *ECCV 2018*.

3. **PyTorch**: Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 2019*.

4. **Medical AI Ethics**: WHO. (2021). Ethics and governance of artificial intelligence for health.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👥 Authors & Acknowledgments

**Project Team**: [Club/MLS]

**Special Thanks**:
- National Institutes of Health (NIH) for the dataset
- PyTorch and Streamlit communities
- Medical professionals who labeled the data
- Club members and mentors



## 🎓 Educational Value

This project demonstrates:
- **Research Skills**: Literature review, dataset selection
- **Technical Skills**: Deep learning, PyTorch, GPU programming
- **Software Engineering**: Code organization, version control
- **Domain Knowledge**: Medical imaging, healthcare AI
- **Communication**: Documentation, presentation, visualization
- **Impact**: Real-world application for global health

Perfect for:
- Computer Science portfolios
- Machine Learning course projects
- Research publications
- Job interviews in AI/ML
- Graduate school applications

---

## 🌍 Impact & Applications

### Current Applications
- Educational tool for medical training
- Research platform for malaria detection algorithms
- Demonstration of AI in healthcare

### Potential Real-World Use
- Field diagnostic tools in endemic regions
- Telemedicine platforms
- Large-scale epidemiological studies
- Quality control in diagnostic labs
- Screening in resource-limited settings

### Social Impact
- Reduces diagnosis time from hours to seconds
- Lowers cost of malaria screening
- Enables detection in remote areas
- Supports WHO malaria elimination goals
- Demonstrates democratization of healthcare through AI

---

<div align="center">

**Built with ❤️ using PyTorch and Streamlit**

⭐ Star this repo if you find it helpful!

[Report Bug](https://github.com/farhat-zenim/malaria-detection/issues) · 
[Request Feature](https://github.com/farhat-zenim/malaria-detection/issues)

</div>
