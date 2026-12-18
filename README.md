# RetailMind – Machine Learning & Deep Learning Project

RetailMind is an end-to-end machine learning and deep learning project focused on customer churn prediction and fashion product image classification.

The project progresses from traditional machine learning models to artificial neural networks (ANNs) and convolutional neural networks (CNNs), covering data preprocessing, feature engineering, model training, evaluation, and model persistence.

---

## Project Objectives

- Predict customer churn using machine learning classification algorithms.
- Perform hyperparameter tuning and feature engineering.
- Compare traditional ML models with an Artificial Neural Network.
- Build a CNN for fashion product image classification.
- Develop reusable data preprocessing and prediction workflows.
- Evaluate models using appropriate classification metrics.

---

## Technologies Used

| Category | Tools |
|---|---|
| Language | Python |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Image Processing | PIL, TensorFlow Image API |
| Dataset Download | KaggleHub |
| Model Persistence | Joblib, Keras |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

---

# Project Progress

## Day 1 – Data Collection and Preprocessing

**Objective:** Prepare the Telco Customer Churn dataset for machine learning.

Tasks completed:

- Loaded the Telco Customer Churn dataset.
- Inspected dataset dimensions, data types, and missing values.
- Removed the `customerID` column.
- Converted `TotalCharges` into a numerical column.
- Handled missing values.
- Encoded the target variable `Churn`:
  - No → 0
  - Yes → 1
- Performed stratified train-test splitting.
- Created a reusable preprocessing pipeline using Scikit-learn.

Preprocessing pipeline:

- Numerical features:
  - Median imputation
  - Standard scaling
- Categorical features:
  - Most frequent imputation
  - One-hot encoding

**Dataset:** Telco Customer Churn – 7,043 records.

**Artifacts:**
- `cleaneddata.csv`
- `models/churn_pipeline.joblib`

---

## Day 2 – Model Comparison

**Objective:** Establish machine learning baselines and identify the best-performing model.

Models trained:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Support Vector Machine (SVM)

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

**Outcome:** Random Forest was selected as the leading model for further experimentation.

Saved model artifacts:

- `models/decision_tree.joblib`
- `models/random_forest.joblib`
- `models/svm.joblib`

---

## Day 3 – Hyperparameter Tuning

**Objective:** Improve model performance through systematic hyperparameter optimization.

Tasks completed:

- Applied Stratified K-Fold cross-validation.
- Used GridSearchCV for hyperparameter tuning.
- Compared Decision Tree, Random Forest, and SVM.
- Evaluated training and validation recall.
- Selected the tuned Random Forest model as the champion model.

Best cross-validation recall scores:

| Model | Best CV Recall |
|---|---:|
| Random Forest | 0.850167 |
| SVM | 0.835452 |
| Decision Tree | 0.782609 |

**Outcome:** Tuned Random Forest achieved the highest cross-validation recall.

Saved artifacts:

- `models/churn_v3.joblib`
- `reports/tuning_results.json`

---

## Day 4 – Feature Engineering and Ensemble Experiments

**Objective:** Improve churn prediction through domain-based feature engineering and model comparison.

New features engineered:

- `TenureGroup`
- `IsNewCustomer`
- `IsLongTermCustomer`
- `AverageMonthlyCharge`
- `ChargeRatio`
- `ServiceCount`
- `UsesMultipleServices`
- `IsMonthToMonth`
- `HasLongTermContract`
- `UsesElectronicBilling`

Experiments performed:

- Feature importance analysis.
- Feature selection using the fitted Random Forest estimator.
- Training models on engineered features.
- Comparing the original tuned Random Forest with engineered-feature models.
- Experimenting with XGBoost.

Evaluation metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

**Outcome:** Compared the impact of feature engineering on model performance.

Saved artifacts (confirm actual files in the repository):

- `models/churn_v4.joblib`
- `reports/day4_model_comparison.csv`

---

## Day 5 – Artificial Neural Network for Customer Churn Prediction

**Objective:** Build a deep learning model to predict customer churn and compare it with the traditional machine learning champion.

### MNIST Warm-up

Before building the churn ANN, explored neural network fundamentals using the MNIST handwritten digit dataset.

Topics covered:

- Neural network architecture
- Input and output layers
- Dense layers
- ReLU activation
- Softmax activation
- Adam optimizer
- Loss functions
- Training and validation accuracy
- Loss visualization across epochs

### ANN for Churn Prediction

Built a feedforward Artificial Neural Network using TensorFlow/Keras.

Architecture:

- Input layer
- Dense layer – 128 neurons, ReLU
- Dropout – 0.3
- Dense layer – 64 neurons, ReLU
- Dropout – 0.2
- Dense layer – 32 neurons, ReLU
- Output layer – 1 neuron, Sigmoid

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss: Binary Crossentropy
- Batch size: 32
- Maximum epochs: 50
- Early stopping based on validation loss
- Class weighting to address class imbalance

The existing Day 3 preprocessing pipeline was reused to avoid duplicating preprocessing logic.

### Evaluation

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Classification report
- Confusion matrix

Compared the ANN against the tuned Random Forest model from Day 3.

Saved artifacts:

- `models/churn_v5.keras`
- `models/ann_preprocessor.joblib`

---

## Day 6 – Fashion Product Image Classification Using CNN

**Objective:** Build a Convolutional Neural Network to classify real-world fashion product images into their respective categories.

This module introduces computer vision and image classification to the RetailMind project.

### Part 1 – Fashion-MNIST CNN Warm-up

Used the Fashion-MNIST dataset to understand CNN fundamentals.

Dataset:

- 60,000 training images
- 10,000 test images
- Image dimensions: 28 × 28
- Grayscale images
- 10 fashion categories

CNN architecture:

- Conv2D – 32 filters
- MaxPooling2D
- Conv2D – 64 filters
- MaxPooling2D
- Flatten
- Dropout
- Dense – 128 neurons
- Softmax output layer

Topics covered:

- Convolution
- Feature extraction
- Max pooling
- Flattening
- Dropout
- Softmax classification
- Training and validation curves
- Confusion matrix

### Part 2 – Real Fashion Product Dataset

Used the Kaggle dataset:

`paramaggarwal/fashion-product-images-small`

Downloaded using KaggleHub.

Dataset components:

- `styles.csv` – product metadata
- `images/` – fashion product images

The `articleType` column was used as the target classification category.

### Part 3 – Data Preparation

Tasks completed:

- Loaded product metadata.
- Matched product IDs with image filenames.
- Removed records without valid image files or category labels.
- Filtered categories with at least 100 images.
- Encoded category labels using LabelEncoder.
- Performed stratified train-validation-test splitting.

Dataset split:

- 70% Training
- 15% Validation
- 15% Testing

### Part 4 – TensorFlow Image Pipeline

Built a reusable `tf.data` input pipeline.

Image preprocessing:

- Image decoding
- Resizing to 128 × 128
- RGB conversion
- Pixel normalization to the range [0, 1]
- Batching
- Dataset shuffling
- Prefetching

Applied horizontal flipping as a training-time augmentation.

### Part 5 – CNN for Real Product Images

Built a CNN using TensorFlow/Keras.

Architecture:

- Input layer – 128 × 128 × 3
- Conv2D – 32 filters
- MaxPooling2D
- Conv2D – 64 filters
- MaxPooling2D
- Conv2D – 128 filters
- MaxPooling2D
- GlobalAveragePooling2D
- Dense – 128 neurons
- Dropout – 0.4
- Softmax output layer

Training configuration:

- Optimizer: Adam
- Learning rate: 0.001
- Loss: Sparse Categorical Crossentropy
- Metric: Accuracy
- Maximum epochs: 20
- Early stopping based on validation loss
- Model checkpointing to preserve the best model

### Part 6 – Evaluation

Evaluated the trained CNN using:

- Test accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix

Also analyzed category-level classification performance to identify visually similar categories that may be confused by the model.

### Part 7 – Product Image Prediction

Created a reusable prediction function that:

1. Accepts a product image path.
2. Reads and decodes the image.
3. Resizes it to 128 × 128.
4. Normalizes pixel values.
5. Passes the image to the trained CNN.
6. Returns the predicted product category and confidence score.

Also implemented top-three category predictions.

### Saved Artifacts

- `models/best_product_cnn.keras`
- `models/fashion_product_cnn.keras`
- `models/product_class_mapping.json`
- `models/product_image_config.json`

---


```



Day 8 – Explainable Vision (Grad-CAM)
1. Objective
Implemented Grad-CAM (Gradient-weighted Class Activation Mapping) to understand which regions of a product image influence the predictions made by our VGG16 image classifier.
2. What we covered
1. Loaded the pretrained Day 7 fine-tuned VGG16 model.
2. Identified the last convolutional layer: block5_conv3.
3. Created a Grad-CAM model to extract feature maps and predictions.
4. Loaded and preprocessed product images.
5. Generated predictions using the trained classifier.
6. Used TensorFlow's GradientTape to calculate gradients.
7. Calculated importance weights for feature maps.
8. Generated a Grad-CAM heatmap to highlight important image regions.
3. Challenges faced and solutions
Challenge	Solution
Grad-CAM model connection error	Created a separate feature extractor for the nested VGG16 model and connected it to the classification layers.
Incorrect image dimensions	Changed image resizing from 224 × 224 to 128 × 128, matching the trained model.
Matrix multiplication error	Replaced @ with tf.reduce_sum() for weighted feature-map aggregation.
Incorrect tensor dimensions	Investigated batch dimension handling and corrected feature-map extraction.

4. Key learnings
- Understanding how Grad-CAM explains CNN predictions.
- Working with nested Keras models.
- Understanding feature maps and gradients.
- Using GradientTape for gradient calculation.
- Understanding how CNN models focus on different image regions.
5. Final outcome
Completed
 Grad-CAM implementation and heatmap generation using the existing VGG16 classifier without retraining.

Day 8 takeaway: We moved beyond simply predicting product classes and explored how to interpret the visual information influencing our model's predictions.

## Day 9 – RNN / LSTM Based Demand Forecasting

### Objective
Implemented a time-series demand forecasting module using an LSTM (Long Short-Term Memory) neural network to predict the next day's store sales based on historical sales data. The objective is to support better inventory planning and reduce the risk of overstocking and stockouts.

### Dataset
- **Dataset:** Rossmann Store Sales
- **Source:** [Kaggle – Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales/data)
- Selected Store 1 for the initial forecasting implementation.
- Used historical daily sales records as the forecasting feature.

### Implementation

1. **Data Loading and Preprocessing**
   - Loaded the Rossmann dataset using Pandas.
   - Converted the Date column into datetime format.
   - Selected sales records for a single store.
   - Sorted records chronologically.
   - Set the date as the DataFrame index and handled missing observations.

2. **Data Splitting and Normalization**
   - Divided the dataset into 80% training data and 20% testing data.
   - Used chronological splitting to prevent future data leakage.
   - Normalized sales values using the maximum sales value from the training dataset.

3. **Sequence Generation**
   - Implemented a sliding-window approach to prepare time-series data.
   - Used the previous 30 consecutive days of sales to predict the next day's sales.
   - Reshaped the input data into the 3D format required by LSTM:
     `(samples, time_steps, features)`.

4. **LSTM Model Development**
   - Built a Sequential neural network using TensorFlow and Keras.
   - Added an LSTM layer with 32 units.
   - Added a Dense output layer with one neuron for next-day sales prediction.
   - Compiled the model using the Adam optimizer and Mean Squared Error (MSE) loss function.

5. **Model Training**
   - Trained the model for 20 epochs.
   - Used a batch size of 32.
   - Disabled shuffling to maintain the chronological order of training sequences.

6. **Model Evaluation**
   - Generated predictions on the testing dataset.
   - Calculated Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
   - Compared actual and predicted sales values.
   - Visualized the results to inspect forecasting performance.

7. **Model Saving and Forecasting**
   - Saved the trained model in Keras format as `demand_lstm.keras`.
   - Used the latest 30 consecutive days of sales data to generate a next-day sales forecast.
   - Prepared the forecasting module for future integration with RetailMind's inventory planning functionality.

### Model Architecture


Input Layer (30 time steps, 1 feature)
              |
         LSTM (32 Units)
              |
          Dense (1)
              |
     Next-Day Sales Prediction


### Technologies Used
- Python
- Pandas
- TensorFlow
- Keras
- Matplotlib


### Output
- Trained LSTM demand forecasting model.
- Actual versus predicted sales comparison.
- MAE and RMSE evaluation metrics.
- Next-day store sales prediction.
- Saved model: `models/demand_lstm.keras`


## Day 10 – Seq2Seq & Attention-Based Demand Forecasting

### Objective
Extended the Day 9 LSTM demand forecasting model to predict multiple future days using a Sequence-to-Sequence (Seq2Seq) architecture with an Attention mechanism.

### Dataset
- Dataset: Rossmann Store Sales
- Store selected: Store 1
- Target variable: Sales

### Implementation

1. **Data Preparation**
   - Loaded the Rossmann sales dataset.
   - Selected sales records for Store 1.
   - Converted the Date column into datetime format.
   - Sorted sales records chronologically.
   - Applied an 80:20 chronological train-test split.
   - Normalized sales using the maximum training sales value.

2. **Sequence Generation**
   - Used the previous 30 days as input.
   - Generated the next 14 days as target output.
   - Implemented a sliding-window approach to create training and testing sequences.

3. **Seq2Seq Model Development**
   - Implemented an Encoder-Decoder LSTM architecture.
   - Used the Encoder LSTM to learn historical sales patterns.
   - Used RepeatVector to prepare the decoder input for 14 future time steps.
   - Implemented an Attention mechanism to identify relevant historical information.
   - Used a Dense output layer to generate 14-day sales predictions.

4. **Model Training**
   - Optimizer: Adam
   - Loss Function: Mean Squared Error (MSE)
   - Evaluation Metric: Mean Absolute Error (MAE)
   - Used EarlyStopping to reduce unnecessary training and help prevent overfitting.

5. **Model Evaluation**
   - Evaluated the Seq2Seq model using MAE and RMSE.
   - Compared its performance with the Day 9 single-step LSTM model.
   - Used recursive forecasting with the Day 9 model to generate comparable 14-day predictions.

6. **Attention Visualization**
   - Extracted attention weights from the trained model.
   - Created a heatmap to visualize how the decoder focuses on historical time steps while predicting future sales.

7. **Future Demand Forecasting**
   - Generated sales predictions for the next 14 days.
   - Visualized historical sales alongside predicted sales.
   - Exported future predictions into a CSV file.

### Model Architecture

**Input:** Previous 30 days of sales

**Architecture:**
- Encoder LSTM (32 units)
- Decoder LSTM (32 units)
- Attention Mechanism
- Concatenation Layer
- Dense Output Layer

**Output:** Next 14 days of predicted sales

### Technologies Used
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

### Files Generated

| File | Description |
|---|---|
| `10_seq2seq_attention_forecasting.ipynb` | Day 10 implementation notebook |
| `demand_seq2seq_attention.keras` | Trained Seq2Seq Attention model |
| `demand_forecast_14_days.csv` | 14-day future sales predictions |
| `day9_day10_comparison.csv` | Performance comparison between Day 9 and Day 10 |

### Key Learnings
- Understanding Sequence-to-Sequence learning.
- Understanding Encoder-Decoder LSTM architecture.
- Implementing Attention mechanisms in time-series forecasting.
- Performing multi-step sales forecasting.
- Evaluating forecasting models using MAE and RMSE.
- Visualizing attention weights to understand model focus.

### Outcome
Successfully implemented an Attention-based Seq2Seq forecasting pipeline to predict 14 days of future sales and compare its performance against the Day 9 LSTM baseline.


Day 11 Summary — GANs & VAEs: Image Augmentation
Project: RetailMind AI

Objective: Explore generative models to create synthetic product images and address underrepresented product categories.
1. What we covered
- Downloaded the Fashion Product Images (Small) dataset containing 44,441 images.
- Loaded styles.csv and analysed the distribution of 143 product categories.
- Identified underrepresented categories.
- Selected Leggings (177 images) for experimentation.
- Prepared images by resizing them to 128 × 128 and normalizing pixel values between 0 and 1.
- Split the dataset into training and validation sets (80:20).
2. VAE implementation
Built a Variational Autoencoder using TensorFlow/Keras.
- Implemented the Encoder.
- Implemented the Decoder.
- Created the Sampling Layer.
- Defined reconstruction loss and KL divergence.
- Implemented a custom training step to handle Keras 3 compatibility.
- Trained the VAE for 100 epochs.
3. Challenges faced and solutions
Challenge	Resolution
Fashion dataset missing	Downloaded and integrated the dataset.
KerasTensor error	Implemented custom VAE training logic.
Missing call() method	Added the forward-pass implementation.
Keras loss and validation errors	Updated training configuration and custom steps.
Blurry generated images	Compared generated and reconstructed images to evaluate quality.
Model serialization error	Identified the need for custom serialization or saving weights separately.

4. Results
- Successfully trained the VAE.
- Reconstruction loss decreased during training.
- The model learned basic product shapes and silhouettes.
- Generated images remained blurry and lacked realistic details.
- Synthetic images were not added to the classifier's training dataset.


### Day 13 – Transformers & BERT: Text Intelligence


Objective: Introduce transformer-based NLP into RetailMind by fine-tuning a pretrained BERT model for sentiment classification.

Tasks Completed:

Set up the Hugging Face environment using Transformers, Datasets and Accelerate.

Loaded the Amazon Polarity dataset using Hugging Face Datasets.

Inspected review titles, content and binary sentiment labels (Negative: 0, Positive: 1).

Combined review titles and content for sentiment analysis.

Loaded the pretrained bert-base-uncased tokenizer.

Tokenized reviews using padding, truncation and a maximum sequence length of 128.

Loaded BERT using AutoModelForSequenceClassification with two output classes.

Fine-tuned BERT using Hugging Face Trainer.

Evaluated the model using Accuracy, Precision, Recall and F1-score.

Tested sentiment predictions on sample product reviews.

Generated a classification report for class-wise performance.

Saved the fine-tuned model and tokenizer locally for future inference.




## Day 12 – NLP & Classical Text Processing

### Objective
Implemented a classical NLP sentiment analysis module to analyze Amazon product reviews and identify customer sentiment using traditional machine learning techniques.

### Dataset
- **Dataset:** Amazon Polarity (`fancyzhx/amazon_polarity`)
- Reused the dataset from Day 13 (BERT experiment).
- Training samples: 10,000
- Testing samples: 2,000
- Classes: Positive (1) and Negative (0).
- Combined review titles and content into a single text column.

### Implementation

1. **Dataset Preparation**
   - Loaded the Amazon Polarity dataset.
   - Converted the dataset into Pandas DataFrames.
   - Combined review titles and content.

2. **Text Preprocessing using NLTK**
   - Converted text to lowercase.
   - Removed HTML tags and special characters.
   - Applied word tokenization.
   - Removed English stopwords while preserving negation words (`not`, `no`, `nor`).

3. **TF-IDF Vectorization**
   - Converted cleaned reviews into numerical feature representations.
   - Used unigrams and bigrams.
   - Limited vocabulary to 10,000 features.
   - Applied document frequency filtering.

4. **Sentiment Classification**
   - Implemented Logistic Regression as the classical sentiment classifier.
   - Trained the model using TF-IDF features.
   - Generated predictions for test reviews.

5. **Model Evaluation**
   - Evaluated using:
     - Accuracy
     - Precision
     - Recall
     - F1-score
     - Classification Report
     - Confusion Matrix
   - Analyzed important positive and negative sentiment words using Logistic Regression coefficients.

6. **Model Persistence**
   - Saved the trained TF-IDF vectorizer and Logistic Regression model.
   - Reloaded the saved artifacts and tested predictions on new reviews.

### Challenges Faced & Solutions

- **Missing NLTK Stopwords:** Encountered a LookupError because the stopwords corpus was unavailable. Resolved it by downloading the corpus separately.
- **Missing Punkt Tab Resource:** The tokenizer required the `punkt_tab` resource. Downloaded it and configured the NLTK data directory.
- **Model Storage:** Ensured model artifacts were saved in the root-level `RetailMind/models/` directory rather than inside the notebooks folder.

# Day 14 – LLM Applications: Summarization & Chatbot

## Overview
Day 14 focused on building practical LLM-powered applications for RetailMind. We implemented customer review summarization using Hugging Face Transformers and developed a product-support chatbot using the Google Gemini API.

## 1. Review Summarization

Implemented abstractive text summarization using the pretrained `facebook/bart-large-cnn` model.

**Topics covered:**
- Extractive vs. abstractive summarization.
- Hugging Face summarization pipeline.
- Summarizing individual and multiple customer reviews.
- Chunk-based summarization.
- Map-Reduce summarization.
- ROUGE-1, ROUGE-2 and ROUGE-L evaluation.

## 2. Chunk-Based Summarization

Implemented a chunk-based approach to handle multiple customer reviews.

**Workflow:**
1. Divide reviews into smaller chunks.
2. Generate individual summaries for each chunk.
3. Combine the generated summaries.
4. Generate a final consolidated summary.

## 3. LLM API Integration

Integrated Google's Gemini API using the official `google-genai` Python SDK.

**Topics covered:**
- API authentication using environment variables.
- Gemini model selection.
- Sending prompts and receiving generated responses.
- Understanding system, user and assistant roles.

## 4. RetailMind Product Chatbot

Developed a product-support chatbot capable of answering questions based on product metadata and customer reviews.

**Implemented features:**
- System prompts for defining chatbot behaviour.
- Structured prompt templates.
- Product metadata grounding.
- Customer review analysis.
- API error handling.
- Multi-turn conversations using conversation history.

## 5. Modular Assistant Architecture

Created a reusable `assistant.py` module to expose both AI capabilities.

# Day 15: Diffusion – Marketing Imagery

## Objective

Build a creative module for **RetailMind AI** that generates product marketing images using **Stable Diffusion**.

## What We Implemented

- Loaded Stable Diffusion v1.5 using `diffusers`.
- Used GPU acceleration through Google Colab.
- Created prompts from product **category, style, and setting**.
- Added **negative prompts** to reduce unwanted image features.
- Used **guidance scale** to control prompt adherence.
- Added a **fixed seed** for reproducible outputs.
- Created a small reusable **prompt library**.
- Combined everything into a reusable marketing-image generation module.

## Workflow

**Product Metadata → Prompt → Negative Prompt + Guidance → Stable Diffusion → Marketing Image**

## Challenges Faced

### 1. Hugging Face Access

The local environment could not access Hugging Face models, resulting in a `JSONDecodeError`.

**Solution:** Moved the Stable Diffusion implementation to **Google Colab**, where the model could be downloaded successfully.

### 2. Colab Was Using CPU

The initial Colab runtime detected `cpu`, which would make Stable Diffusion generation slow.

**Solution:** Changed the Colab hardware accelerator to **GPU**, enabling CUDA.

### 3. `torch_dtype` Deprecation Warning

`diffusers` warned that `torch_dtype` will be deprecated.

**Solution:** Updated the model-loading configuration to use `dtype=torch.float16`.

## Outcome

Successfully built a reproducible **Stable Diffusion marketing-image generator** for RetailMind AI using product metadata, prompt controls, and GPU inference.


# Day 16: Product Image Variations and Promo Video

## Project Overview

This project uses an image-to-image diffusion pipeline to create product variations from a catalog image. Different strength and guidance values are tested to balance similarity with creative changes. The selected variation is then combined with the original image to create a 10-second promotional video.

## Modules Completed

1. Installed and imported the required libraries.
2. Uploaded and prepared a catalog image.
3. Loaded the image-to-image diffusion model.
4. Generated the first product variation.
5. Tested different strength and guidance values.
6. Created interpolated transition frames.
7. Generated a 10-second promotional video.
8. Selected and saved the best product variation.
9. Saved the final image and video in the creative output folder.

## Final Outputs

- `creative_outputs/best_product_variation.png`
- `creative_outputs/product_promo_10sec.mp4`

## Challenges and Solutions

- **Maintaining product similarity:** Higher strength values changed the original product too much. We tested multiple strength values and selected a balanced result.
- **Creating a 10-second video:** The initial 30 frames at 10 FPS produced only a 3-second video. We changed the frame count to 100 while keeping 10 FPS.
- **IndexError while displaying variations:** The `variations` list contained more images than the `strength_values` list after rerunning a notebook cell. We reset `variations` before generation and used `zip()` to pair strengths with images safely.
- **Organizing final assets:** The selected image and final video were saved together in the `creative_outputs` folder.

## Technologies Used

- Python
- PyTorch
- Hugging Face Diffusers
- Pillow
- NumPy
- ImageIO
- Google Colab

# Day 17: TTS Voice and Multimodal Product Search

## Project Overview

This project adds voice output and multimodal product search to the RetailMind assistant. It uses CLIP to place product text and images in the same embedding space, allowing users to search the fashion catalog with either text or an image. It also uses a Hugging Face text-to-speech pipeline to speak the assistant's response.

## Modules Completed

1. Installed and imported the required libraries.
2. Loaded the fashion catalog from `styles.csv`.
3. Downloaded and linked the Fashion Product Images Small dataset.
4. Generated CLIP text and image embeddings.
5. Implemented text-to-product image search.
6. Implemented image-to-similar-product search.
7. Generated spoken assistant responses with text-to-speech.
8. Integrated text search, product display, and voice output.

## Dataset

- Kaggle dataset: `paramaggarwal/fashion-product-images-small`
- Catalog file: `data/raw/styles.csv`
- Product images: `data/raw/fashion-product-images-small/images/`

## Technologies Used

- Python
- Google Colab
- PyTorch
- Hugging Face Transformers
- CLIP (`openai/clip-vit-base-patch32`)
- Hugging Face TTS (`facebook/mms-tts-eng`)
- Pandas
- Pillow

## Challenges and Solutions

- **Incorrect dataset path:** The notebook initially searched for `data/fashion/styles.csv`. We inspected the cloned repository and corrected the path to `/content/RetailMind/data/raw/styles.csv`.
- **Missing product images:** The repository contained the product catalog but not the complete image dataset. We downloaded and extracted `paramaggarwal/fashion-product-images-small` from Kaggle.
- **Empty catalog after filtering:** Filtering with incorrect image paths removed all rows. We reloaded the original CSV and created image paths only after confirming the actual image directory.
- **CLIP output error:** In the installed Transformers version, `get_text_features()` and `get_image_features()` returned model output objects. We extracted embeddings using `.pooler_output`.
- **Large dataset size:** To avoid unnecessary memory and processing issues during development, we first tested the complete CLIP workflow on a sample of 10 products.

## Final Workflow

### Text Search

`User text -> CLIP text embedding -> image similarity -> matching products`

### Image Search

`Query image -> CLIP image embedding -> image similarity -> similar products`

### Voice Output

`Assistant response -> text-to-speech pipeline -> audio playback`

## Result

The RetailMind assistant can search fashion products using text or an image and can speak the final product recommendation.




# Day 18 - Vector Database and Semantic Search

## Objective

The goal of Day 18 was to build the retrieval layer for the RetailMind RAG system.

The knowledge base combines:

- Product metadata from `styles.csv`
- Return policy
- Shipping policy
- Frequently asked questions (FAQ)

The data is converted into embeddings and stored in a FAISS vector database so that RetailMind can retrieve information based on semantic meaning rather than only exact keyword matches.

---

## Technologies Used

- Python
- Pandas
- LangChain
- Gemini Embeddings
- FAISS
- Jupyter Notebook

---

## Workflow

The retrieval pipeline implemented today was:

**Data Sources → LangChain Documents → Chunking → Gemini Embeddings → FAISS → Semantic Search**

### 1. Knowledge Base Documents

Created three RetailMind knowledge files:

- `faq.txt`
- `return_policy.txt`
- `shipping_policy.txt`

These were loaded and converted into LangChain `Document` objects with source metadata.

### 2. Document Chunking

Policy and FAQ documents were divided into smaller chunks using `RecursiveCharacterTextSplitter`.

Configuration:

- `chunk_size = 500`
- `chunk_overlap = 100`

The overlap helps preserve context when information occurs near chunk boundaries.

### 3. Product Metadata

Product information was loaded from:

`data/raw/styles.csv`

Useful attributes such as product name, category, type, colour, season and usage were combined into readable product descriptions.

Example:

**Product: Puma Running Shoes. Category: Footwear. Type: Sports Shoes. Colour: Blue. Usage: Sports.**

Each product description was converted into a LangChain `Document` with metadata such as product ID and product name.

A sample of 100 products was used during development to avoid unnecessary embedding API calls.

### 4. Embeddings

The text chunks and product descriptions were converted into numerical embedding vectors using Gemini embeddings.

These vectors represent the semantic meaning of the text and allow queries with different wording but similar meaning to retrieve relevant information.

### 5. FAISS Vector Store

FAISS was used to store and search the embedding vectors.

The database contains both:

- Policy/FAQ knowledge
- Product knowledge

### 6. Semantic Search

Semantic searches were tested with queries such as:

- "How can I return an item?"
- "How long does delivery take?"
- "How can I track my order?"
- "casual blue shirt"
- "sports shoes for men"

The top-k results and similarity scores were inspected to verify retrieval relevance.

### 7. Persistence

The FAISS vector store was saved locally under:

`models/faiss_index/`

This creates:

- `index.faiss`
- `index.pkl`

The stored index can be loaded in future sessions instead of regenerating embeddings for the entire knowledge base.

---

## Challenges Faced

### 1. Incorrect Repository Paths

The notebook was inside a nested `notebooks` directory, so the original relative path incorrectly pointed to `notebooks/data`.

**Solution:**  
Used `pathlib.Path` to correctly identify the RetailMind project root and construct paths to the `data`, `models`, and knowledge-base directories.

### 2. Hugging Face Was Blocked

The original plan was to use the Sentence Transformer model `all-MiniLM-L6-v2`. However, the environment/network blocked access to Hugging Face, preventing the model from downloading.

**Solution:**  
Replaced Hugging Face embeddings with Gemini embeddings while retaining the same LangChain → embeddings → FAISS architecture.

### 3. Malformed `styles.csv` Rows

Pandas raised a `ParserError` because some rows in `styles.csv` contained an unexpected number of fields.

**Solution:**  
Loaded the dataset using:

`on_bad_lines="skip"`

This allowed valid product records to be loaded while ignoring malformed rows.

### 4. Avoiding Unnecessary Embedding Calls

Embedding the entire product catalogue during development would generate unnecessary API calls.

**Solution:**  
Initially used a sample of 100 products to build and validate the complete retrieval pipeline before scaling to the full dataset.

---

## Final Architecture

**Policy/FAQ Documents**  
↓  
Chunking  
↓  
**Gemini Embeddings**  
↓  
**FAISS Vector Store**  
↑  
**Product Metadata from styles.csv**

For every user query:

**User Query → Gemini Embedding → FAISS Similarity Search → Top-k Relevant Documents**

---

## Outcome

By the end of Day 18, RetailMind had a working semantic retrieval system capable of:

- Searching product information based on meaning
- Retrieving return, shipping, and FAQ information
- Ranking relevant results using vector similarity
- Storing document metadata alongside searchable content
- Persisting and reloading the FAISS vector database

This vector store forms the retrieval foundation for the upcoming RAG-based RetailMind assistant.

# Day 19: Grounded RAG Pipeline for Customer Support

## Objective

Build a **Retrieval-Augmented Generation (RAG)** assistant that answers customer and staff questions using information retrieved from the existing knowledge base.

The assistant is designed to:

- Retrieve relevant information from the existing vector store.
- Answer questions using only the retrieved context.
- Provide source-backed responses.
- Avoid generating unsupported answers when the required information is not available.
- Display supporting passages so the generated answer can be verified.

---

## Technologies Used

- Python
- LangChain
- Google Gemini
- Gemini Embeddings
- FAISS
- Jupyter Notebook

---

## Knowledge Base

The existing knowledge base contains information such as:

- FAQs
- Return policy
- Shipping policy

The documents were already processed, embedded, and stored in a **FAISS vector store during Day 18**.

Therefore, Day 19 reused the existing vector store rather than embedding the documents again.

---

## Implementation

### 1. Load the Existing FAISS Vector Store

The FAISS vector database created during Day 18 was loaded along with the same embedding model used to create it.

This allowed the Day 19 application to reuse the previously generated document embeddings.

### 2. Create the Retriever

The FAISS vector store was converted into a LangChain retriever.

For each user question, the retriever searches the vector store and returns the most relevant knowledge-base passages.

### 3. Create the Grounded Prompt

A prompt template was created that instructs Gemini to:

- Answer only from the supplied context.
- Avoid using unsupported information.
- State when sufficient information is unavailable.
- Include the source used for the answer.

### 4. Initialize Gemini

Gemini was used as the language model responsible for generating the final customer-support response.

A low temperature was used to keep responses consistent and grounded.

### 5. Build the RAG Chain

The complete pipeline became:

**User Question → FAISS Retriever → Relevant Passages → Grounded Prompt → Gemini → Answer**

This connects retrieval and generation so Gemini receives relevant knowledge-base context before answering the question.

### 6. Return Supporting Passages

In addition to the generated answer, retrieved passages and their source metadata were displayed.

This allows staff to verify the information used to produce an answer.

### 7. Test Grounded Questions

The pipeline was tested using questions covered by the knowledge base, including:

- "What is the return policy?"
- "What is the shipping policy?"

### 8. Test Missing Context

The assistant was also tested with questions whose answers were not present in the knowledge base.

For these cases, the prompt instructed the model to respond that there was not enough information in the provided knowledge base rather than inventing an answer.

### 9. Grounded Chatbot

Finally, the RAG chain was connected to a simple chatbot loop.

This replaced an ungrounded chatbot flow with one that retrieves relevant information before generating each response.

---

## Challenges Faced and Solutions

### Challenge 1: Empty ChromaDB

Initially, the Day 18 vector store was assumed to be stored in ChromaDB. Although a `chroma.sqlite3` file existed, the `langchain` collection contained **0 documents**.

**Solution:**  
We checked the Day 18 implementation and confirmed that the actual vector store had been created using **FAISS**, not ChromaDB. The existing FAISS index was then loaded instead.

### Challenge 2: Avoiding Duplicate Embeddings

When rebuilding the notebook, we initially started loading, splitting, and embedding the knowledge-base documents again.

**Solution:**  
We confirmed that these steps had already been completed on Day 18. The Day 19 implementation was corrected to reuse the existing FAISS vector store rather than recreate embeddings.

### Challenge 3: Incorrect Gemini Embeddings Import

An incorrect class name, `ChatGoogleGenerativeAIEmbeddings`, caused an `ImportError`.

**Solution:**  
The import was corrected to:

`GoogleGenerativeAIEmbeddings`

### Challenge 4: Preventing Ungrounded Answers

A normal LLM can answer using information outside the provided knowledge base.

**Solution:**  
A grounded prompt was created instructing Gemini to answer only from the retrieved context and explicitly state when the required information is unavailable.

---

## Final Result

By the end of Day 19, the project had a working grounded RAG pipeline that:

- Reuses the Day 18 FAISS vector store.
- Retrieves relevant passages for user questions.
- Sends those passages to Gemini as context.
- Generates grounded answers.
- Includes source information.
- Shows supporting passages for verification.
- Handles questions whose answers are missing from the knowledge base.
- Provides a simple customer-support chatbot interface.

## RAG Flow

**Question → FAISS → Relevant Context → Prompt → Gemini → Grounded Answer + Source**


# Day 20 - Advanced RAG: Hybrid Retrieval, Re-ranking & Evaluation

## Overview

Day 20 focused on improving the existing RetailMind RAG system from Day 19 by introducing **hybrid retrieval, cross-encoder re-ranking, and RAGAS-based evaluation**.

## Work Completed

- Reused the existing **FAISS vector store** from Day 19.
- Added **BM25 keyword retrieval**.
- Combined BM25 and FAISS results to create a **hybrid retrieval pipeline**.
- Removed duplicate retrieved documents.
- Added **cross-encoder re-ranking** to rank retrieved passages by relevance.
- Created a small evaluation dataset using questions grounded in:
  - Return policy
  - Shipping policy
  - RetailMind FAQ
- Generated answers using **Gemini** with the reranked context.
- Evaluated the RAG pipeline using **RAGAS** metrics:
  - Faithfulness
  - Answer Relevancy
  - Context Precision
  - Context Recall
- Compared the improved Day 20 pipeline against the **Day 19 FAISS-only baseline**.
- Recorded the final retrieval configuration and evaluation scores.

## Final Pipeline

**User Query → BM25 + FAISS → Merge Results → Cross-Encoder Re-ranking → Top Contexts → Gemini → Answer**

## Challenges Faced

### Hugging Face Access

The local environment could not download the cross-encoder model from Hugging Face because of network restrictions.

**Solution:** Moved the cross-encoder portion to Google Colab, where the model could be downloaded.

### Incorrect Colab Paths

The original local project paths did not match the Colab filesystem, causing FAISS and knowledge-base files to be missing.

**Solution:** Updated the project paths to use `/content/RetailMind` and located the actual knowledge base under `data/Untitled Folder/knowledge_base`.

## Outcome

Day 20 extended the basic Day 19 RAG pipeline into a more advanced retrieval system and added a structured evaluation process to compare retrieval and answer quality.


# Day 21 - AI Agents and Tool Use

## Overview

In Day 21 of the RetailMind project, we extended the existing RAG-based customer support assistant into an **AI agent capable of selecting and using tools**.

The agent can now decide whether a user query requires order information, inventory information, or knowledge-base retrieval.

## What We Built

- Loaded the **Online Retail II** transaction dataset.
- Created an **order lookup tool** using invoice numbers.
- Created an **inventory lookup tool** using product StockCodes.
- Added clear LangChain tool descriptions to help the LLM select the correct tool.
- Used **Gemini function/tool calling** to:
  - Select the appropriate tool.
  - Extract arguments from natural-language questions.
  - Execute the selected tool.
- Added graceful handling for invalid orders, products, and tool failures.
- Reused the existing **Day 19 FAISS RAG pipeline** as a knowledge-base tool.
- Connected order lookup, inventory lookup, and RAG into a single agent workflow.

## Agent Flow

**User Query → Gemini Agent → Tool Selection → Tool Execution → Final Response**

Available tools:

- `check_order` - Retrieves order details using an invoice number.
- `check_inventory` - Retrieves product quantity information using a StockCode.
- `search_knowledge_base` - Uses the existing FAISS RAG pipeline for policies, FAQs, shipping, returns, and other knowledge-base questions.

## Challenges Faced

### Gemini API Authentication

The Gemini request initially returned a `401 UNAUTHENTICATED` error because the API key was not being correctly loaded.

**Solution:** Loaded the API key securely from the project's `.env` file and recreated the Gemini model after loading the environment variables.

### Reusing the Previous RAG Pipeline

The Day 19 `rag_chain` existed in a different notebook and therefore was not directly available in the Day 21 notebook.

**Solution:** Reused the existing FAISS index and recreated only the minimum retriever, prompt, and RAG chain required by Day 21 instead of rebuilding or re-indexing the knowledge base.

## Result

The RetailMind assistant can now both **answer questions using RAG** and **use tools to retrieve order and inventory information**, providing the foundation for an agentic customer-support system.


# Day 22 - Multi-Agent Retail Support with LangGraph

## Overview

Day 22 extends the existing RetailMind support system into a **multi-agent workflow using LangGraph**.

The workflow uses a supervisor to route customer requests to specialized agents while reusing the order, inventory, and RAG capabilities developed previously.

## Agents

- **Supervisor Agent** - determines which specialized agent should handle the request.
- **Order Agent** - retrieves order and invoice information.
- **Inventory Agent** - checks product stock and availability.
- **Support Agent** - answers policy and FAQ questions using the existing RAG pipeline.

## Workflow

```text
User Request
     ↓
Supervisor
     ↓
 ┌─────────┬───────────┬───────────┐
 ↓         ↓           ↓
Order    Inventory   Support
Agent     Agent       Agent
 ↓         ↓           ↓
 └──────→ Final Response
```

For multi-step requests, agents share information through the LangGraph state.

Example:

```text
Supervisor → Order Agent → Inventory Agent → Final Response
```

The Order Agent can retrieve an order's StockCodes and pass them through shared state to the Inventory Agent.

## Key Features

- LangGraph-based multi-agent orchestration
- Supervisor-based request routing
- Shared state between agents
- Agent-to-agent handoffs
- Order and inventory lookup using the Retail II dataset
- Policy/FAQ support using the existing FAISS RAG pipeline
- Grounded final responses using specialized agent outputs

## Technologies

- Python
- LangGraph
- LangChain
- Google Gemini
- FAISS
- Pandas

## Outcome

The RetailMind assistant can now coordinate specialized agents instead of relying on a single agent, including handling multi-step requests that require information from more than one capability.
