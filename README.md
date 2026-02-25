# Capstone Project: Multi-Modal Emotion Detection from Memes

## Project Overview

This project aims to predict the emotional and sentiment attributes of memes by leveraging **text captions** and **image data**. The goal is to demonstrate how multi-modal machine learning can combine different data sources for better understanding of complex emotional expressions.

## Dataset

* Number of samples: 6992 memes
* Key columns:

  * `image_name`: Filename of the meme image
  * `text_ocr`: OCR extracted text from image
  * `text_corrected`: Corrected text captions
  * `humour`, `sarcasm`, `offensive`, `motivational`: Meme attributes
  * `overall_sentiment`: Target label (positive, neutral, negative, very_positive)

Dataset source: Kaggle **Emotion in Memes** dataset

## Methodology

1. **Data Cleaning**

   * Removed unnecessary columns and duplicates
   * Filled missing text values using `text_corrected` or `text_ocr`
   * Standardized text to lowercase

2. **Exploratory Data Analysis (EDA)**

   * Target variable distribution analysis (`overall_sentiment`, `humour`, `sarcasm`)
   * Text-based features: text length, word count
   * Top 20 most common words in captions
   * Image-based features: width, height, aspect ratio
   * Random sample images for visual inspection

3. **Feature Engineering**

   * Created numerical features from text (length, word count)
   * TF-IDF vectorization for text

4. **Baseline Model**

   * Logistic Regression on TF-IDF text features
   * Train-test split (80-20) with stratification
   * Evaluation metrics: Accuracy, Classification Report, Confusion Matrix

5. **Future Work**

   * Add CNN for image feature extraction
   * Add LSTM / Transformer for text sequence modeling
   * Combine text and image features for multi-modal deep learning

## Results

* Text-only Logistic Regression baseline achieved reasonable accuracy
* Certain text features and common words are predictive of sentiment
* Image features provide additional context for future models

## Key Findings

* Dataset moderately imbalanced; most memes are positive or very_positive
* Text length and word count vary widely
* Common words like "funny", "challenge" frequently appear in memes
* Random image samples show diverse meme formats and styles

## Notebook

The Jupyter notebook `multimodal_emotion_capstone.ipynb` contains all code for:

* Data loading and cleaning
* EDA and feature engineering
* Text and image visualization
* Baseline model training and evaluation
* Saving cleaned dataset

## How to Run

1. Place images in `../images/`
2. Place raw CSV in `../data/raw/labels.csv`
3. Run the notebook cells sequentially in Jupyter Notebook or JupyterLab
4. The cleaned dataset will be saved to `../data/processed/cleaned_memes.csv`

## Portfolio Highlights

* Multi-modal dataset handling (text + images)
* Visual EDA and interpretable plots
* Baseline machine learning model with clear evaluation
* Ready for extension to deep learning models

## References

* Kaggle Dataset: [Memotion Dataset 7k](https://www.kaggle.com/datasets/williamscott701/memotion-dataset-7k)
# multi-modal-meme-emotion
