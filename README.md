# Capstone Project: Multi-Modal Emotion Detection from Memes

## Project Overview

This project predicts the emotional and sentiment attributes of memes using both **text captions** and **image data**. The objective is to demonstrate how multi-modal machine learning can combine visual and textual information to better understand complex emotional expressions.

---

## Dataset

- **Number of samples:** 6992 memes  
- **Key columns:**
  - `image_name`: Meme image filename
  - `text_ocr`: OCR-extracted text from the image
  - `text_corrected`: Corrected meme caption text
  - `humour`, `sarcasm`, `offensive`, `motivational`: Meme attributes
  - `overall_sentiment`: Target label (`positive`, `neutral`, `negative`, `very_positive`)

**Dataset source:** Kaggle — *Memotion Dataset 7k*

---

## Methodology

### 1. Data Cleaning
- Removed unnecessary columns and duplicate rows  
- Filled missing text values using `text_corrected`, with fallback to `text_ocr`  
- Standardized text (lowercase)  

---

### 2. Exploratory Data Analysis (EDA)
- Distribution analysis of:
  - `overall_sentiment`
  - `humour`, `sarcasm`  
- Text features:
  - Text length
  - Word count  
- Top 20 most frequent words  
- Image features:
  - Width, height, aspect ratio  
- Random image visualization  

---

### 3. Feature Engineering
- Text features:
  - Character length
  - Word count  
- TF-IDF vectorization (baseline)  
- Image metadata extraction  

---

## Models Implemented

### 🔹 1. Baseline Model (Text Only)
📄 Notebook: `notebooks/01_logistic_regression_baseline.ipynb`

- TF-IDF + Logistic Regression  
- Stratified train-test split (80/20)  
- Evaluation:
  - Accuracy
  - Classification report
  - Confusion matrix  

---

### 🔹 2. Multi-Modal Deep Learning Model
📄 Notebook: `notebooks/02_cnn_lstm_multimodal.ipynb`

- CNN (EfficientNet) for image feature extraction  
- LSTM for text sequence modeling  
- Feature fusion (image + text)  
- Regularization:
  - Dropout  
  - L2 regularization  
  - Learning rate tuning  
- Training visualization:
  - Accuracy vs Epochs  
  - Loss vs Epochs  

---

## Results

| Model | Features Used | Accuracy (Approx.) | Behavior |
|------|-------------|------------------|---------|
| Logistic Regression | Text (TF-IDF) | ~65–68% | Strong baseline |
| CNN + LSTM (Initial) | Image + Text | ~40–45% | Overfitting observed |
| CNN + LSTM (Final Tuned) | Image + Text | ~44–45% | Stable and generalizable |

---

## Key Findings

- Dataset is moderately imbalanced (more positive samples)  
- Text features are highly predictive of sentiment  
- Image features add contextual information but require further tuning  
- Regularization significantly reduced overfitting  
- Model performance plateaued, indicating scope for advanced architectures  

---

## Conclusion

This project demonstrates the effectiveness of **multi-modal learning** for meme emotion detection. Initial deep learning models showed overfitting, which was mitigated through dropout, L2 regularization, and learning rate tuning.

The final CNN + LSTM model achieved stable performance and successfully integrated both text and image features. While the text-only baseline remains competitive, the multimodal approach provides a strong foundation for future improvements.

### Future Improvements
- Use **BERT / Transformer models** for text  
- Fine-tune CNN layers for better image representation  
- Apply advanced feature fusion techniques  
- Add explainability (Grad-CAM, attention visualization)  

---

## Notebook

Run notebooks in sequence:

- `notebooks/01_logistic_regression_baseline.ipynb`
- `notebooks/02_cnn_lstm_multimodal.ipynb`

These notebooks include:
- preprocessing
- exploratory data analysis
- baseline modeling
- multi-modal deep learning
- training visualization
- evaluation 

---

## How to Run

1. Place images in:

images/


2. Place dataset in:

data/raw/labels.csv


3. Run notebooks:

notebooks/01_logistic_regression_baseline.ipynb
notebooks/02_cnn_lstm_multimodal.ipynb


4. The cleaned dataset will be saved to 

data/processed/cleaned_memes.csv


---

## Portfolio Highlights

- Multi-modal machine learning (text + images)  
- End-to-end pipeline: EDA → modeling → evaluation  
- Baseline vs deep learning comparison  
- Overfitting detection and correction  
- Training visualization and interpretation  

---

## References

- Kaggle Dataset: https://www.kaggle.com/datasets/williamscott701/memotion-dataset-7k  

---

## Repository

**multi-modal-meme-emotion**
