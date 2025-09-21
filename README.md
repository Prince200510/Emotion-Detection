# 🎭 Real-time Facial Emotion Detection with Analytics

A comprehensive Python application that performs real-time facial emotion detection using your webcam, featuring advanced analytics, live statistics, and detailed post-session reports.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8.0+-green.svg)
![DeepFace](https://img.shields.io/badge/DeepFace-0.0.79+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## ✨ Features

### 🎯 **Real-time Emotion Detection**

- **7 Emotion Recognition**: Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral
- **Live Video Feed**: Real-time webcam processing with face detection
- **Multi-face Support**: Detects and tracks multiple faces simultaneously
- **Face Tracking**: Consistent face IDs across frames for smooth experience

### 📊 **Live Analytics Dashboard**

- **Real-time Statistics**: Live emotion frequency and session metrics
- **Performance Monitoring**: FPS counter and thread monitoring
- **Confidence Tracking**: Real-time confidence scores for detections
- **Top Emotions Display**: Shows most frequent emotions during session

### 📈 **Comprehensive Post-session Analysis**

- **6 Different Graphs**: Distribution, timeline, confidence, transitions, and more
- **Detailed Statistics**: Emotion frequency, stability scores, confidence analysis
- **Data Export**: JSON, CSV, and PNG files with complete session data
- **Transition Analysis**: Emotion change patterns and stability metrics

### 🚀 **Performance Optimized**

- **Multi-threading**: Non-blocking emotion analysis
- **Smart Processing**: Configurable detection intervals for performance
- **Memory Management**: Automatic cleanup of old data
- **GPU Support**: Compatible with TensorFlow GPU acceleration

## 🎨 Screenshots

### Real-time Detection Interface

```
┌─────────────────────────────────────────┐
│ 📊 LIVE EMOTION ANALYTICS              │
│ Session: 45.3s    Detections: 127      │
│ Rate: 2.8/s       Avg Conf: 78.2%      │
│                                         │
│ Top Emotions:                           │
│ 1. Happy: 35.4%                        │
│ 2. Neutral: 25.2%                      │
│ 3. Surprise: 18.1%                     │
└─────────────────────────────────────────┘
```

### Post-session Analytics Dashboard

- **Emotion Distribution Pie Chart**
- **Timeline Graph** showing emotion changes
- **Confidence Analysis** over time
- **Transition Heatmap** between emotions
- **Average Scores** for all emotions
- **Confidence Distribution** histogram

## 🛠️ Installation

### Prerequisites

- Python 3.8 or higher
- Working webcam
- Windows/macOS/Linux

### Quick Install

```bash
# Clone the repository
git clone https://github.com/Prince200510/Emotion-Detection.git

# Install dependencies
pip install -r requirements.txt

# Run the application
python Emotion-Detection.py
```

### Manual Installation

```bash
pip install opencv-python deepface tensorflow matplotlib numpy pillow
```

## 🚀 Usage

### Basic Usage

```bash
python Emotion-Detection.py
```

### Controls

| Key | Action                                   |
| --- | ---------------------------------------- |
| `q` | Quit and generate comprehensive analysis |
| `r` | Reset face tracking                      |
| `s` | Save screenshot with emotion annotations |
| `c` | Clear emotion log (restart session)      |
| `h` | Toggle help panel                        |

### Configuration

Modify these parameters in the script for custom behavior:

```python
detector = CompleteEmotionDetector(
    camera_index=0,        # Camera to use (0, 1, 2...)
    detection_interval=15  # Frames between analysis (lower = more frequent)
)
```

## 📊 Output Files

After each session, the following files are automatically generated:

### 📈 **Comprehensive Analysis Graph**

- `emotion_analysis_complete_YYYYMMDD_HHMMSS.png`
- Contains 6 different visualization charts
- High-resolution (300 DPI) for presentations

### 💾 **Complete Data Export**

- `emotion_complete_data_YYYYMMDD_HHMMSS.json`
- Full session data with timestamps and confidence scores
- Perfect for further analysis or machine learning

### 📄 **Summary Report**

- `emotion_detailed_summary_YYYYMMDD_HHMMSS.csv`
- Emotion statistics with percentages and confidence levels
- Ready for Excel or data analysis tools

## 📋 Example Analysis Output

```
🎭 COMPREHENSIVE EMOTION ANALYSIS REPORT
============================================================
📊 SESSION SUMMARY
-------------------------
Duration: 45.3 seconds
Total Detections: 127
Detection Rate: 2.8 per second
Average Confidence: 78.2%
Dominant Emotion: Happy (45 times)

📈 EMOTION FREQUENCY BREAKDOWN
-----------------------------------
Happy     :  45 ( 35.4%) ████████████████████
Neutral   :  32 ( 25.2%) ██████████████
Surprise  :  23 ( 18.1%) ██████████
Sad       :  15 ( 11.8%) ██████
Angry     :   8 (  6.3%) ███
Fear      :   3 (  2.4%) █
Disgust   :   1 (  0.8%) ▌

⏱️  TIMELINE ANALYSIS
--------------------
Emotion Changes: 23
Stability Score: 81.9%

🎯 CONFIDENCE ANALYSIS
----------------------
Average Confidence: 78.2%
Highest Confidence: 94.7%
Lowest Confidence: 45.3%
Confidence Std Dev: 12.8%
```

## 🎯 Supported Emotions

| Emotion         | Color  | Description                           |
| --------------- | ------ | ------------------------------------- |
| 😊 **Happy**    | Green  | Joy, contentment, positive feelings   |
| 😢 **Sad**      | Blue   | Sorrow, disappointment, melancholy    |
| 😠 **Angry**    | Red    | Anger, frustration, irritation        |
| 😲 **Surprise** | Yellow | Shock, amazement, unexpected reaction |
| 😨 **Fear**     | Purple | Anxiety, worry, apprehension          |
| 🤢 **Disgust**  | Teal   | Revulsion, distaste, aversion         |
| 😐 **Neutral**  | Gray   | Calm, no strong emotional expression  |

## ⚙️ Technical Details

### Architecture

- **Face Detection**: OpenCV Haar Cascade Classifier
- **Emotion Recognition**: DeepFace with pre-trained neural networks
- **Face Tracking**: Custom algorithm with stability optimization
- **Analytics**: Real-time data processing with matplotlib visualization

### Performance

- **Real-time Processing**: 15-30 FPS depending on hardware
- **Multi-threading**: Emotion analysis runs in separate threads
- **Memory Efficient**: Automatic cleanup and optimization
- **Scalable**: Handles multiple faces simultaneously

### Dependencies

```
opencv-python>=4.8.0    # Computer vision and camera access
deepface>=0.0.79        # Facial emotion recognition
tensorflow>=2.13.0      # Deep learning backend
matplotlib>=3.7.0       # Graph generation and visualization
numpy>=1.24.0          # Numerical computations
pillow>=10.0.0         # Image processing support
```

## 🔧 Troubleshooting

### Camera Issues

**Problem**: "Cannot open camera"

```bash
# Solutions:
1. Check camera connection and permissions
2. Close other applications using the camera
3. Try different camera index: camera_index=1
4. On Windows: Run as administrator
```

**Problem**: Poor detection accuracy

```bash
# Solutions:
1. Ensure good lighting on your face
2. Look directly at the camera
3. Reduce detection_interval for more frequent analysis
4. Check camera resolution and focus
```

### Installation Issues

**Problem**: Import errors

```bash
# For OpenCV issues:
pip install opencv-python-headless

# For TensorFlow compatibility:
pip install tf-keras

# For general package conflicts:
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

### Performance Issues

**Problem**: Low FPS or lag

```bash
# Solutions:
1. Increase detection_interval (e.g., 30)
2. Close other resource-intensive applications
3. Use GPU acceleration: pip install tensorflow-gpu
4. Reduce camera resolution in the code
```

## 📱 Platform Support

| Platform       | Status          | Notes                               |
| -------------- | --------------- | ----------------------------------- |
| ✅ **Windows** | Fully Supported | DirectShow camera support           |
| ✅ **macOS**   | Fully Supported | May require camera permissions      |
| ✅ **Linux**   | Fully Supported | May need additional OpenCV packages |

## 🤝 Contributing

Contributions are welcome! Here are some ways you can help:

1. **🐛 Report Bugs**: Open an issue with detailed description
2. **💡 Suggest Features**: Share your ideas for improvements
3. **🔧 Submit PRs**: Fix bugs or add new features
4. **📖 Improve Docs**: Help make documentation better
5. **🧪 Test**: Try on different platforms and report results

## 🙏 Acknowledgments

- **[DeepFace](https://github.com/serengil/deepface)** - Facial emotion recognition framework
- **[OpenCV](https://opencv.org/)** - Computer vision library
- **[TensorFlow](https://tensorflow.org/)** - Machine learning platform
- **Contributors** - Thanks to all who have contributed to this project

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/Prince200510/Emotion-Detection/issues)
- **Discussions**: [GitHub Discussions](https://github.com/Prince200510/Emotion-Detection/discussions)
- **Email**: princemaurya8879@gmail.com

## 🔮 Future Features

- [ ] **Web Interface**: Browser-based emotion detection
- [ ] **Mobile App**: Android/iOS emotion detection
- [ ] **Voice Analysis**: Combined audio-visual emotion detection
- [ ] **Cloud Integration**: Save data to cloud storage
- [ ] **Real-time Streaming**: Live stream emotion analysis
- [ ] **Machine Learning**: Custom emotion model training
- [ ] **API Integration**: REST API for external applications
- [ ] **Group Analysis**: Multiple people emotion tracking

---

⭐ **If you find this project helpful, please give it a star!** ⭐

