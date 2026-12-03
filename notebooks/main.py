###DAY 1


import warnings

warnings.filterwarnings("ignore")
# Imports the libraries needed for the churn model.
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

# Loads the bank customer churn dataset.
df = pd.read_csv("data/churn.csv")

# Shows the dataset structure, missing values and target balance.
print(df.info())
print(df.isnull().sum())
print(df["Exited"].value_counts())

# Removes unnecessary columns and separates inputs from the target.
X = df.drop(columns=["Exited", "CustomerId", "Surname"])
y = df["Exited"]

# Splits the dataset into training and testing data.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Separates numerical and categorical columns.
numeric_columns = X.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = X.select_dtypes(include=["str"]).columns

# Scales numerical columns and converts categorical columns into numbers.
preprocessor = ColumnTransformer(
    [
        ("num", StandardScaler(), numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ]
)

# Creates and trains the baseline Logistic Regression pipeline.
model = Pipeline(
    [("preprocessor", preprocessor), ("classifier", LogisticRegression(max_iter=1000))]
)

model.fit(X_train, y_train)

# Calculates and prints the required model performance metrics.
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# Saves the complete pipeline so it can be used in later days.
joblib.dump(model, "models/churn_pipeline.joblib")


# Uses the saved pipeline to predict whether a new customer will exit.
def predict(customer_data):
    saved_model = joblib.load("models/churn_pipeline.joblib")
    return saved_model.predict(customer_data)


###DAY 2

# Imports the three Day 2 classification models.
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Creates the Decision Tree, Random Forest and SVM models.
day2_models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(probability=True, random_state=42),
}

# Trains each model using the same Day 1 preprocessing and compares the results.
results = {}

for name, classifier in day2_models.items():

    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "ROC-AUC": roc_auc,
        "Pipeline": pipeline,
    }

# Prints the performance of all three models.
for name, result in results.items():
    print(name)
    print("Accuracy:", result["Accuracy"])
    print("Precision:", result["Precision"])
    print("Recall:", result["Recall"])
    print("ROC-AUC:", result["ROC-AUC"])
    print()

# Selects the model with the highest churn recall.
best_model_name = max(results, key=lambda name: results[name]["Recall"])
best_model = results[best_model_name]["Pipeline"]

print("Best Model:", best_model_name)

# Saves the Day 2 champion model alongside the Day 1 model.
joblib.dump(best_model, "models/day2_champion.joblib")


###DAY 3

# Imports the Day 3 tools for tuning and cross-validation.
from sklearn.model_selection import GridSearchCV, cross_val_score

# Creates simple parameter grids for the three Day 2 models.
parameter_grids = {
    "Decision Tree": {
        "classifier__max_depth": [3, 5, 10],
        "classifier__min_samples_split": [2, 5],
    },
    "Random Forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [5, 10, None],
    },
    "SVM": {"classifier__C": [0.1, 1, 10], "classifier__kernel": ["linear", "rbf"]},
}

# Tunes each model using GridSearchCV with cross-validation.
tuned_results = {}

for name, classifier in day2_models.items():

    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

    grid_search = GridSearchCV(pipeline, parameter_grids[name], cv=5, scoring="recall")

    grid_search.fit(X_train, y_train)

    tuned_results[name] = {
        "Model": grid_search.best_estimator_,
        "Best Parameters": grid_search.best_params_,
        "CV Recall": grid_search.best_score_,
    }

# Prints the best parameters and cross-validation recall for each model.
for name, result in tuned_results.items():
    print(name)
    print("Best Parameters:", result["Best Parameters"])
    print("CV Recall:", result["CV Recall"])
    print()

# Compares training and validation scores to check bias and variance.
for name, result in tuned_results.items():

    tuned_model = result["Model"]

    train_score = tuned_model.score(X_train, y_train)

    validation_scores = cross_val_score(
        tuned_model, X_train, y_train, cv=5, scoring="accuracy"
    )

    print(name)
    print("Training Accuracy:", train_score)
    print("Validation Accuracy:", validation_scores.mean())
    print()

# Selects the tuned model with the highest cross-validation recall.
best_tuned_model_name = max(
    tuned_results, key=lambda name: tuned_results[name]["CV Recall"]
)

best_tuned_model = tuned_results[best_tuned_model_name]["Model"]

print("Day 3 Champion:", best_tuned_model_name)

# Saves the final tuned Day 3 champion model.
joblib.dump(best_tuned_model, "models/churn_v3.joblib")


###DAY 4

# Imports the Day 4 tools for feature selection, PCA and ensemble models.
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from xgboost import XGBClassifier

# Creates simple new features from the bank churn dataset.
X_day4 = X.copy()
X_day4["Balance_Age_Ratio"] = X_day4["Balance"] / X_day4["Age"]
X_day4["Salary_Age_Ratio"] = X_day4["EstimatedSalary"] / X_day4["Age"]
X_day4["Balance_Per_Product"] = X_day4["Balance"] / X_day4["NumOfProducts"]

# Splits the Day 4 data into training and testing data.
X_train_day4, X_test_day4, y_train_day4, y_test_day4 = train_test_split(
    X_day4, y, test_size=0.2, random_state=42, stratify=y
)

# Separates the numerical and categorical columns after feature engineering.
numeric_day4 = X_day4.select_dtypes(include=["int64", "float64"]).columns
categorical_day4 = X_day4.select_dtypes(include=["str"]).columns

# Creates preprocessing for the new Day 4 features.
preprocessor_day4 = ColumnTransformer(
    [
        ("num", StandardScaler(), numeric_day4),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_day4),
    ]
)

# Creates the Random Forest and XGBoost ensemble models.
ensemble_models = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss"),
}

# Trains and compares the Day 4 ensemble models.
day4_results = {}

for name, classifier in ensemble_models.items():

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor_day4),
            ("feature_selection", SelectKBest(score_func=f_classif, k=10)),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train_day4, y_train_day4)

    y_pred = pipeline.predict(X_test_day4)
    y_prob = pipeline.predict_proba(X_test_day4)[:, 1]

    day4_results[name] = {
        "Model": pipeline,
        "Accuracy": accuracy_score(y_test_day4, y_pred),
        "Precision": precision_score(y_test_day4, y_pred),
        "Recall": recall_score(y_test_day4, y_pred),
        "ROC-AUC": roc_auc_score(y_test_day4, y_prob),
    }

# Prints the performance of the Day 4 ensemble models.
for name, result in day4_results.items():
    print(name)
    print("Accuracy:", result["Accuracy"])
    print("Precision:", result["Precision"])
    print("Recall:", result["Recall"])
    print("ROC-AUC:", result["ROC-AUC"])
    print()

# Selects the Day 4 model with the highest churn recall.
day4_champion_name = max(day4_results, key=lambda name: day4_results[name]["Recall"])

day4_champion = day4_results[day4_champion_name]["Model"]

print("Day 4 Champion:", day4_champion_name)

# Saves the final Day 4 churn model.
joblib.dump(day4_champion, "models/churn_v4.joblib")


###DAY 5

# Imports the Day 5 tools needed to build and train the ANN.
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

# Preprocesses the same bank churn data for the neural network.
X_train_ann = preprocessor_day4.fit_transform(X_train_day4)
X_test_ann = preprocessor_day4.transform(X_test_day4)

# Creates a simple feed-forward ANN with a sigmoid output.
ann = Sequential(
    [
        Dense(16, activation="relu", input_shape=(X_train_ann.shape[1],)),
        Dense(8, activation="relu"),
        Dense(1, activation="sigmoid"),
    ]
)

# Compiles the ANN for binary churn prediction.
ann.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

# Stops training when validation loss stops improving.
early_stopping = EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)

# Trains the ANN using validation data and early stopping.
ann.fit(
    X_train_ann,
    y_train_day4,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1,
)

# Makes churn predictions using the trained ANN.
ann_prob = ann.predict(X_test_ann, verbose=0).ravel()
ann_pred = (ann_prob >= 0.5).astype(int)

# Calculates and prints the ANN performance metrics.
ann_accuracy = accuracy_score(y_test_day4, ann_pred)
ann_precision = precision_score(y_test_day4, ann_pred)
ann_recall = recall_score(y_test_day4, ann_pred)
ann_roc_auc = roc_auc_score(y_test_day4, ann_prob)

print("ANN Accuracy:", ann_accuracy)
print("ANN Precision:", ann_precision)
print("ANN Recall:", ann_recall)
print("ANN ROC-AUC:", ann_roc_auc)

# Compares the ANN recall with the Day 4 classical champion.
print("Day 4 Champion Recall:", day4_results[day4_champion_name]["Recall"])
print("ANN Recall:", ann_recall)

# Saves the trained Day 5 ANN model.
ann.save("models/churn_ann.keras")


### DAY 6

# Imports the Day 6 TensorFlow and Keras tools needed for the CNN.
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dropout

# Loads the Fashion-MNIST training and testing images.
(X_train_cnn, y_train_cnn), (X_test_cnn, y_test_cnn) = fashion_mnist.load_data()

# Normalises the image pixel values between 0 and 1.
X_train_cnn = X_train_cnn / 255.0
X_test_cnn = X_test_cnn / 255.0

# Adds one channel dimension so the images can be given to the CNN.
X_train_cnn = X_train_cnn[..., None]
X_test_cnn = X_test_cnn[..., None]

# Creates a simple CNN for classifying the 10 product categories.
cnn = Sequential(
    [
        Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation="relu"),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(64, activation="relu"),
        Dense(10, activation="softmax"),
    ]
)

# Compiles the CNN for product image classification.
cnn.compile(
    optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
)

# Trains the CNN on the Fashion-MNIST images.
cnn.fit(
    X_train_cnn, y_train_cnn, epochs=10, batch_size=32, validation_split=0.2, verbose=1
)

# Evaluates and prints the CNN accuracy on the test images.
cnn_loss, cnn_accuracy = cnn.evaluate(X_test_cnn, y_test_cnn, verbose=0)

print("CNN Accuracy:", cnn_accuracy)

# Creates and prints the confusion matrix for the CNN predictions.
cnn_predictions = cnn.predict(X_test_cnn, verbose=0)
cnn_predicted_classes = cnn_predictions.argmax(axis=1)

from sklearn.metrics import confusion_matrix

cnn_confusion_matrix = confusion_matrix(y_test_cnn, cnn_predicted_classes)

print("Confusion Matrix:")
print(cnn_confusion_matrix)

# Saves the Day 6 product image classifier.
cnn.save("models/catalog_cnn.keras")


###DAY 7

# Imports the Day 7 tools for transfer learning and object detection.
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model
from ultralytics import YOLO

# Creates a pretrained MobileNetV2 model without its original output layer.
base_model = MobileNetV2(weights="imagenet", include_top=False, input_shape=(96, 96, 3))

# Freezes the pretrained layers for transfer learning.
base_model.trainable = False

# Adds a new classification head for the 10 product categories.
x = GlobalAveragePooling2D()(base_model.output)
output = Dense(10, activation="softmax")(x)

transfer_model = Model(inputs=base_model.input, outputs=output)

# Compiles the transfer learning model.
transfer_model.compile(
    optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
)

# Resizes Fashion-MNIST images and converts them to three channels.
X_train_transfer = tf.image.resize(X_train_cnn, (96, 96))
X_test_transfer = tf.image.resize(X_test_cnn, (96, 96))

X_train_transfer = tf.image.grayscale_to_rgb(X_train_transfer)
X_test_transfer = tf.image.grayscale_to_rgb(X_test_transfer)

# Trains the new classification head while keeping the base model frozen.
transfer_model.fit(
    X_train_transfer,
    y_train_cnn,
    epochs=5,
    batch_size=32,
    validation_split=0.2,
    verbose=1,
)

# Fine-tunes the top layers of the pretrained model.
base_model.trainable = True

for layer in base_model.layers[:-20]:
    layer.trainable = False

transfer_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

transfer_model.fit(
    X_train_transfer,
    y_train_cnn,
    epochs=3,
    batch_size=32,
    validation_split=0.2,
    verbose=1,
)

# Evaluates transfer learning accuracy against the Day 6 CNN.
transfer_loss, transfer_accuracy = transfer_model.evaluate(
    X_test_transfer, y_test_cnn, verbose=0
)

print("Day 6 CNN Accuracy:", cnn_accuracy)
print("Transfer Learning Accuracy:", transfer_accuracy)

# Saves the Day 7 transfer learning classifier.
transfer_model.save("models/product_transfer_model.keras")

# Loads a pretrained YOLO model for product object detection.
yolo_model = YOLO("yolov8n.pt")

# Detects and locates objects in a catalog image using bounding boxes.
yolo_results = yolo_model("product_image.jpg")

# Saves the detected image with its bounding boxes.
for result in yolo_results:
    result.save(filename="detected_product.jpg")


###DAY 8


# Builds segmentation, background removal and Grad-CAM explainability for the vision module.
import cv2
import numpy as np
from tensorflow.keras.layers import Input, UpSampling2D, Concatenate
from tensorflow.keras.models import Model

# Creates simple product masks from the Fashion-MNIST images.
X_segmentation = X_train_cnn.astype("float32")
y_segmentation = (X_segmentation > 0.1).astype("float32")

# Builds a small U-Net-style segmentation model.
segmentation_input = Input(shape=(28, 28, 1))

conv1 = Conv2D(16, 3, activation="relu", padding="same")(segmentation_input)
pool1 = MaxPooling2D(2)(conv1)

conv2 = Conv2D(32, 3, activation="relu", padding="same")(pool1)
pool2 = MaxPooling2D(2)(conv2)

bridge = Conv2D(64, 3, activation="relu", padding="same")(pool2)

up1 = UpSampling2D(2)(bridge)
up1 = Concatenate()([up1, conv2])
conv3 = Conv2D(32, 3, activation="relu", padding="same")(up1)

up2 = UpSampling2D(2)(conv3)
up2 = Concatenate()([up2, conv1])
conv4 = Conv2D(16, 3, activation="relu", padding="same")(up2)

segmentation_output = Conv2D(1, 1, activation="sigmoid")(conv4)

segmentation_model = Model(segmentation_input, segmentation_output)

# Compiles and trains the segmentation model.
segmentation_model.compile(
    optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"]
)

segmentation_model.fit(
    X_segmentation,
    y_segmentation,
    epochs=5,
    batch_size=32,
    validation_split=0.2,
    verbose=1,
)

# Predicts a product mask and places the product on a white background.
sample_image = X_test_cnn[0]
predicted_mask = segmentation_model.predict(sample_image[None, ...], verbose=0)[0]

binary_mask = (predicted_mask > 0.5).astype("uint8")

product_image = (sample_image * 255).astype("uint8")
white_background = np.full_like(product_image, 255)

clean_product_image = cv2.bitwise_and(
    product_image, product_image, mask=binary_mask[:, :, 0]
)

inverse_mask = cv2.bitwise_not(binary_mask[:, :, 0])

clean_background = cv2.bitwise_and(
    white_background, white_background, mask=inverse_mask
)

catalog_image = cv2.add(clean_product_image, clean_background)

cv2.imwrite("clean_catalog_image.png", catalog_image)

# Creates a Grad-CAM heatmap for the transfer learning classifier.
last_conv_layer = base_model.get_layer("Conv_1")

grad_model = Model(
    transfer_model.input, [last_conv_layer.output, transfer_model.output]
)

gradcam_image = X_test_transfer[0:1]

with tf.GradientTape() as tape:
    convolution_output, predictions = grad_model(gradcam_image)
    predicted_class = tf.argmax(predictions[0])
    class_score = predictions[:, predicted_class]

gradients = tape.gradient(class_score, convolution_output)
weights = tf.reduce_mean(gradients, axis=(0, 1, 2))

heatmap = tf.reduce_sum(convolution_output[0] * weights, axis=-1)

heatmap = tf.maximum(heatmap, 0)
heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
heatmap = cv2.resize(heatmap.numpy(), (96, 96))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

original_image = np.uint8(X_test_transfer[0].numpy() * 255)
gradcam_result = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)

cv2.imwrite("gradcam_product.png", gradcam_result)

# Saves the Day 8 segmentation model.
segmentation_model.save("models/product_segmentation.keras")


###DAY 9
# Loads the sales data and creates a daily time series for one store and product.
sales_df = pd.read_csv("data/train.csv", parse_dates=["date"])

sales_series = (
    sales_df[
        (sales_df["store"] == sales_df["store"].iloc[0])
        & (sales_df["item"] == sales_df["item"].iloc[0])
    ]
    .groupby("date")["sales"]
    .sum()
    .sort_index()
    .asfreq("D")
    .fillna(0)
)

# Keeps the most recent 20 percent of the sales data for testing.
split_index = int(len(sales_series) * 0.8)

train_series = sales_series.iloc[:split_index]
test_series = sales_series.iloc[split_index:]

# Scales the sales data using only the training data.
train_min = train_series.min()
train_max = train_series.max()

scaled_series = (sales_series - train_min) / (train_max - train_min)

# Creates look-back windows for next-day demand prediction.
look_back = 30
X_lstm = []
y_lstm = []

for i in range(look_back, len(scaled_series)):
    X_lstm.append(scaled_series.iloc[i - look_back : i].values)
    y_lstm.append(scaled_series.iloc[i])

X_lstm = tf.convert_to_tensor(X_lstm, dtype=tf.float32)
y_lstm = tf.convert_to_tensor(y_lstm, dtype=tf.float32)

X_lstm = tf.expand_dims(X_lstm, axis=2)

# Splits the windows into training and testing data without shuffling.
window_split = split_index - look_back

X_train_lstm = X_lstm[:window_split]
X_test_lstm = X_lstm[window_split:]
y_train_lstm = y_lstm[:window_split]
y_test_lstm = y_lstm[window_split:]

# Builds a simple LSTM model for next-day demand forecasting.
lstm_model = Sequential(
    [tf.keras.layers.Input(shape=(look_back, 1)), tf.keras.layers.LSTM(50), Dense(1)]
)

# Compiles the LSTM model.
lstm_model.compile(optimizer="adam", loss="mse")

# Trains the LSTM model using validation data.
lstm_model.fit(
    X_train_lstm,
    y_train_lstm,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    shuffle=False,
    verbose=1,
)

# Converts predictions and actual values back to their original sales units.
scaled_predictions = lstm_model.predict(X_test_lstm, verbose=0).ravel()

actual_sales = y_test_lstm.numpy() * (train_max - train_min) + train_min
predicted_sales = scaled_predictions * (train_max - train_min) + train_min

# Calculates and prints MAE and RMSE in the original sales units.
mae = tf.reduce_mean(tf.abs(actual_sales - predicted_sales))
rmse = tf.sqrt(tf.reduce_mean(tf.square(actual_sales - predicted_sales)))

print("MAE:", float(mae))
print("RMSE:", float(rmse))

# Plots the actual and predicted demand values.
forecast_results = pd.DataFrame({"Actual": actual_sales, "Predicted": predicted_sales})

forecast_results.plot(title="Actual vs Predicted Demand", figsize=(10, 5))

# Saves the Day 9 demand forecasting model.
lstm_model.save("models/demand_lstm.keras")


###DAY 10

# Creates multi-step windows for seven-day demand forecasting.
forecast_horizon = 7

X_seq2seq = []
y_seq2seq = []
target_indexes = []

for i in range(look_back, len(scaled_series) - forecast_horizon + 1):
    X_seq2seq.append(scaled_series.iloc[i - look_back : i].values)
    y_seq2seq.append(scaled_series.iloc[i : i + forecast_horizon].values)
    target_indexes.append(i)

X_seq2seq = np.array(X_seq2seq, dtype="float32")[..., None]
y_seq2seq = np.array(y_seq2seq, dtype="float32")[..., None]
target_indexes = np.array(target_indexes)

# Splits the sequence data while keeping the latest period for testing.
train_mask = target_indexes + forecast_horizon <= split_index
test_mask = target_indexes >= split_index

X_train_seq2seq = X_seq2seq[train_mask]
y_train_seq2seq = y_seq2seq[train_mask]

X_test_seq2seq = X_seq2seq[test_mask]
y_test_seq2seq = y_seq2seq[test_mask]

# Builds the encoder for reading the historical demand window.
encoder_input = tf.keras.layers.Input(shape=(look_back, 1), name="encoder_input")

encoder_output, encoder_state_h, encoder_state_c = tf.keras.layers.LSTM(
    64, return_sequences=True, return_state=True, name="encoder"
)(encoder_input)

# Builds the decoder for producing seven future demand values.
decoder_input = tf.keras.layers.RepeatVector(forecast_horizon)(encoder_state_h)

decoder_output = tf.keras.layers.LSTM(64, return_sequences=True, name="decoder")(
    decoder_input, initial_state=[encoder_state_h, encoder_state_c]
)

# Adds attention so the decoder can focus on useful historical days.
attention_output, attention_scores = tf.keras.layers.AdditiveAttention(
    name="attention"
)([decoder_output, encoder_output], return_attention_scores=True)

combined_output = tf.keras.layers.Concatenate()([decoder_output, attention_output])

forecast_output = tf.keras.layers.TimeDistributed(Dense(1), name="forecast")(
    combined_output
)

# Creates and compiles the Seq2Seq attention model.
seq2seq_model = Model(inputs=encoder_input, outputs=forecast_output)

seq2seq_model.compile(optimizer="adam", loss="mse")

# Trains the model to forecast the next seven days.
seq2seq_model.fit(
    X_train_seq2seq,
    y_train_seq2seq,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    shuffle=False,
    verbose=1,
)

# Predicts seven future demand values for every test window.
scaled_seq2seq_predictions = seq2seq_model.predict(X_test_seq2seq, verbose=0)

actual_seq2seq = y_test_seq2seq.squeeze(-1) * (train_max - train_min) + train_min

predicted_seq2seq = (
    scaled_seq2seq_predictions.squeeze(-1) * (train_max - train_min) + train_min
)

# Calculates the multi-step MAE and RMSE in original sales units.
seq2seq_mae = tf.reduce_mean(tf.abs(actual_seq2seq - predicted_seq2seq))

seq2seq_rmse = tf.sqrt(tf.reduce_mean(tf.square(actual_seq2seq - predicted_seq2seq)))

print("Day 9 LSTM RMSE:", float(rmse))
print("Seq2Seq MAE:", float(seq2seq_mae))
print("Seq2Seq RMSE:", float(seq2seq_rmse))

# Plots the actual and predicted demand for the first test forecast.
multi_step_results = pd.DataFrame(
    {"Actual": actual_seq2seq[0], "Predicted": predicted_seq2seq[0]}
)

multi_step_results.plot(title="Seven-Day Actual vs Predicted Demand", figsize=(10, 5))

# Creates a model that returns the attention weights.
attention_model = Model(inputs=encoder_input, outputs=attention_scores)

attention_weights = attention_model.predict(X_test_seq2seq[:1], verbose=0)[0]

# Plots the attention given to each historical day.
attention_dataframe = pd.DataFrame(
    attention_weights,
    columns=[f"History Day {day + 1}" for day in range(look_back)],
    index=[f"Forecast Day {day + 1}" for day in range(forecast_horizon)],
)

attention_dataframe.T.plot(title="Attention Weights", figsize=(10, 5))

# Saves the Day 10 multi-step demand forecasting model.
seq2seq_model.save("models/demand_seq2seq_attention.keras")

###DAY 11

# Finds the product class with the lowest Day 6 classification accuracy.
class_accuracy_before = []

for class_number in range(10):
    class_mask = y_test_cnn == class_number
    class_accuracy = np.mean(
        cnn_predicted_classes[class_mask] == y_test_cnn[class_mask]
    )
    class_accuracy_before.append(class_accuracy)

rare_class = int(np.argmin(class_accuracy_before))

# Selects images from the lowest-performing product class.
rare_images = X_train_cnn[y_train_cnn == rare_class]
rare_images = rare_images * 2.0 - 1.0

# Builds a generator for creating synthetic product images.
generator = Sequential(
    [
        tf.keras.layers.Input(shape=(100,)),
        Dense(7 * 7 * 128),
        tf.keras.layers.Reshape((7, 7, 128)),
        tf.keras.layers.Conv2DTranspose(
            64, 4, strides=2, padding="same", activation="relu"
        ),
        tf.keras.layers.Conv2DTranspose(
            1, 4, strides=2, padding="same", activation="tanh"
        ),
    ]
)

# Builds a discriminator for identifying real and synthetic images.
discriminator = Sequential(
    [
        tf.keras.layers.Input(shape=(28, 28, 1)),
        Conv2D(64, 4, strides=2, padding="same"),
        tf.keras.layers.LeakyReLU(negative_slope=0.2),
        Dropout(0.3),
        Conv2D(128, 4, strides=2, padding="same"),
        tf.keras.layers.LeakyReLU(negative_slope=0.2),
        Dropout(0.3),
        Flatten(),
        Dense(1, activation="sigmoid"),
    ]
)

# Creates the optimizers and loss function for GAN training.
generator_optimizer = tf.keras.optimizers.Adam(0.0002)
discriminator_optimizer = tf.keras.optimizers.Adam(0.0002)
gan_loss = tf.keras.losses.BinaryCrossentropy()

# Trains the generator and discriminator on the selected product class.
batch_size = 64
epochs = 20

rare_dataset = (
    tf.data.Dataset.from_tensor_slices(rare_images)
    .shuffle(len(rare_images))
    .batch(batch_size)
)

for epoch in range(epochs):
    for real_images in rare_dataset:
        current_batch_size = tf.shape(real_images)[0]
        noise = tf.random.normal((current_batch_size, 100))

        with tf.GradientTape() as generator_tape, tf.GradientTape() as discriminator_tape:
            generated_images = generator(noise, training=True)

            real_output = discriminator(real_images, training=True)
            generated_output = discriminator(generated_images, training=True)

            generator_loss = gan_loss(tf.ones_like(generated_output), generated_output)

            discriminator_loss = gan_loss(
                tf.ones_like(real_output), real_output
            ) + gan_loss(tf.zeros_like(generated_output), generated_output)

        generator_gradients = generator_tape.gradient(
            generator_loss, generator.trainable_variables
        )

        discriminator_gradients = discriminator_tape.gradient(
            discriminator_loss, discriminator.trainable_variables
        )

        generator_optimizer.apply_gradients(
            zip(generator_gradients, generator.trainable_variables)
        )

        discriminator_optimizer.apply_gradients(
            zip(discriminator_gradients, discriminator.trainable_variables)
        )

# Generates synthetic images for the lowest-performing product class.
synthetic_images = generator.predict(tf.random.normal((1000, 100)), verbose=0)

synthetic_images = (synthetic_images + 1.0) / 2.0
synthetic_images = np.clip(synthetic_images, 0.0, 1.0)

# Keeps synthetic images with enough visible detail.
image_variance = np.var(synthetic_images, axis=(1, 2, 3))
realistic_mask = image_variance > 0.01
synthetic_images = synthetic_images[realistic_mask]
synthetic_labels = np.full(len(synthetic_images), rare_class)

# Adds the synthetic images to the original classifier training data.
X_train_augmented = np.concatenate([X_train_cnn, synthetic_images], axis=0)

y_train_augmented = np.concatenate([y_train_cnn, synthetic_labels], axis=0)

# Fine-tunes a copy of the Day 6 classifier using the augmented data.
augmented_cnn = tf.keras.models.clone_model(cnn)
augmented_cnn.set_weights(cnn.get_weights())

augmented_cnn.compile(
    optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
)

augmented_cnn.fit(
    X_train_augmented,
    y_train_augmented,
    epochs=5,
    batch_size=32,
    validation_split=0.2,
    verbose=1,
)

# Measures per-class accuracy after adding the synthetic images.
augmented_predictions = augmented_cnn.predict(X_test_cnn, verbose=0).argmax(axis=1)

class_accuracy_after = []

for class_number in range(10):
    class_mask = y_test_cnn == class_number
    class_accuracy = np.mean(
        augmented_predictions[class_mask] == y_test_cnn[class_mask]
    )
    class_accuracy_after.append(class_accuracy)

print("Augmented Class:", rare_class)
print("Accuracy Before:", class_accuracy_before[rare_class])
print("Accuracy After:", class_accuracy_after[rare_class])

# Saves the Day 11 generator and augmented product classifier.
generator.save("models/product_generator.keras")
augmented_cnn.save("models/augmented_catalog_cnn.keras")


###DAY 12
# Imports the Day 12 tools for text cleaning, TF-IDF and sentiment classification.
import re
import nltk
import joblib
import pandas as pd
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Loads the Amazon product review dataset.
reviews_df = pd.read_csv("data/amazon_reviews.csv")

# Downloads and loads English stopwords for review cleaning.
nltk.download("stopwords")
stop_words = set(stopwords.words("english"))


# Cleans reviews by using lowercase text, removing noise and removing stopwords.
def clean_review(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)


reviews_df["clean_text"] = reviews_df["text"].apply(clean_review)

# Separates the cleaned reviews and sentiment labels.
X_text = reviews_df["clean_text"]
y_text = reviews_df["label"]

# Splits the reviews into training and testing data.
X_train_text, X_test_text, y_train_text, y_test_text = train_test_split(
    X_text, y_text, test_size=0.2, random_state=42, stratify=y_text
)

# Creates the TF-IDF and Logistic Regression sentiment pipeline.
sentiment_model = Pipeline(
    [
        ("tfidf", TfidfVectorizer(max_features=5000)),
        ("classifier", LogisticRegression(max_iter=1000)),
    ]
)

# Trains the classical sentiment classifier.
sentiment_model.fit(X_train_text, y_train_text)

# Predicts sentiment and evaluates the baseline model.
sentiment_predictions = sentiment_model.predict(X_test_text)

print("Accuracy:", accuracy_score(y_test_text, sentiment_predictions))
print("Precision:", precision_score(y_test_text, sentiment_predictions))
print("Recall:", recall_score(y_test_text, sentiment_predictions))

# Finds the most informative positive and negative review terms.
tfidf = sentiment_model.named_steps["tfidf"]
classifier = sentiment_model.named_steps["classifier"]

feature_names = tfidf.get_feature_names_out()
coefficients = classifier.coef_[0]

positive_terms = feature_names[coefficients.argsort()[-10:][::-1]]
negative_terms = feature_names[coefficients.argsort()[:10]]

print("Positive Terms:", positive_terms)
print("Negative Terms:", negative_terms)

# Saves the Day 12 review-processing and sentiment module.
joblib.dump(sentiment_model, "models/review_sentiment_pipeline.joblib")


###DAY 13
# Imports the Day 13 tools for BERT sentiment and ticket classification.
import numpy as np
from transformers import AutoTokenizer
from transformers import TFAutoModelForSequenceClassification
from sklearn.metrics import classification_report

# Loads the pretrained BERT tokenizer.
bert_model_name = "distilbert-base-uncased"
bert_tokenizer = AutoTokenizer.from_pretrained(bert_model_name)

# Converts the review text into BERT inputs.
train_tokens = bert_tokenizer(
    X_train_text.tolist(),
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="tf",
)

test_tokens = bert_tokenizer(
    X_test_text.tolist(),
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="tf",
)

# Loads and compiles BERT for sentiment classification.
bert_sentiment_model = TFAutoModelForSequenceClassification.from_pretrained(
    bert_model_name, num_labels=2
)

bert_sentiment_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

# Fine-tunes BERT on the Amazon reviews.
bert_sentiment_model.fit(
    dict(train_tokens),
    np.array(y_train_text),
    validation_split=0.2,
    epochs=2,
    batch_size=16,
    verbose=1,
)

# Evaluates BERT and compares it with the Day 12 baseline.
bert_outputs = bert_sentiment_model.predict(dict(test_tokens), verbose=0).logits

bert_predictions = np.argmax(bert_outputs, axis=1)

bert_accuracy = accuracy_score(y_test_text, bert_predictions)
baseline_accuracy = accuracy_score(y_test_text, sentiment_predictions)

print("Day 12 TF-IDF Accuracy:", baseline_accuracy)
print("Day 13 BERT Accuracy:", bert_accuracy)
print(classification_report(y_test_text, bert_predictions))


# Creates simple support-ticket categories from review text.
def create_ticket_category(text):
    text = str(text).lower()

    if any(word in text for word in ["delivery", "shipping", "late", "arrived"]):
        return 0

    if any(word in text for word in ["refund", "return", "money"]):
        return 1

    if any(word in text for word in ["broken", "damaged", "defective"]):
        return 2

    return 3


reviews_df["ticket_category"] = reviews_df["text"].apply(create_ticket_category)

# Splits the support-ticket text and categories.
X_train_ticket, X_test_ticket, y_train_ticket, y_test_ticket = train_test_split(
    reviews_df["text"],
    reviews_df["ticket_category"],
    test_size=0.2,
    random_state=42,
    stratify=reviews_df["ticket_category"],
)

# Converts the support-ticket text into BERT inputs.
train_ticket_tokens = bert_tokenizer(
    X_train_ticket.tolist(),
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="tf",
)

test_ticket_tokens = bert_tokenizer(
    X_test_ticket.tolist(),
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="tf",
)

# Loads and compiles BERT for support-ticket routing.
ticket_model = TFAutoModelForSequenceClassification.from_pretrained(
    bert_model_name, num_labels=4
)

ticket_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

# Fine-tunes BERT for support-ticket classification.
ticket_model.fit(
    dict(train_ticket_tokens),
    np.array(y_train_ticket),
    validation_split=0.2,
    epochs=2,
    batch_size=16,
    verbose=1,
)

# Evaluates the ticket-routing model for every category.
ticket_outputs = ticket_model.predict(dict(test_ticket_tokens), verbose=0).logits

ticket_predictions = np.argmax(ticket_outputs, axis=1)

print(
    classification_report(
        y_test_ticket,
        ticket_predictions,
        target_names=["Delivery", "Refund", "Damaged Product", "General"],
    )
)

# Saves the Day 13 tokenizer and BERT models.
bert_tokenizer.save_pretrained("models/bert_tokenizer")
bert_sentiment_model.save_pretrained("models/bert_sentiment")
ticket_model.save_pretrained("models/bert_ticket_router")


###DAY 14
# Adds review summarization and a grounded support chatbot with conversation history.
import os
import json
from transformers import pipeline
from openai import OpenAI

# Loads a pretrained review summarization model.
review_summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

# Combines several reviews and creates one theme summary.
review_text = " ".join(reviews_df["text"].astype(str).head(20).tolist())

review_text = review_text[:4000]

review_summary = review_summarizer(
    review_text, max_length=150, min_length=40, do_sample=False
)[0]["summary_text"]

print("Review Summary:", review_summary)

# Loads the product and store policy information.
with open("data/product_policy.txt", "r", encoding="utf-8") as file:
    product_policy = file.read()

# Loads the OpenAI API key from the environment.
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("OPENAI_API_KEY is not set")

client = OpenAI(api_key=api_key)

# Stores the chatbot conversation history.
conversation_history = []


# Answers customer questions using only the product and policy information.
def support_chatbot(customer_question):
    conversation_history.append({"role": "user", "content": customer_question})

    messages = [
        {
            "role": "system",
            "content": (
                "You are the RetailMind customer support assistant. "
                "Give short, polite and helpful answers. "
                "Answer only from the product and policy information below. "
                "If the answer is unavailable, say that the information is unavailable.\n\n"
                f"Product and policy information:\n{product_policy}"
            ),
        }
    ] + conversation_history

    response = client.chat.completions.create(model="gpt-4o-mini", messages=messages)

    answer = response.choices[0].message.content

    conversation_history.append({"role": "assistant", "content": answer})

    return answer


# Saves the Day 14 review summary for the assistant module.
with open("models/review_summary.json", "w", encoding="utf-8") as file:
    json.dump({"review_summary": review_summary}, file, indent=4)


###DAY 15
# Generates reproducible on-brand marketing images with Stable Diffusion.
from diffusers import StableDiffusionPipeline
import torch

# Loads the pretrained Stable Diffusion model.
model_id = "runwayml/stable-diffusion-v1-5"

diffusion_pipeline = StableDiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=torch.float16
)

diffusion_pipeline = diffusion_pipeline.to("cuda")

# Creates a small prompt library using product metadata.
product_prompts = {
    "shoe": "professional product photo of a shoe, modern retail style, studio lighting, clean background",
    "shirt": "professional product photo of a shirt, modern retail style, studio lighting, clean background",
    "bag": "professional product photo of a bag, modern retail style, studio lighting, clean background"
}

negative_prompt = (
    "blurry, low quality, distorted, duplicate, watermark, text"
)

# Generates the same approved image again when the same seed is used.
seed = 42

generator = torch.Generator(device="cuda").manual_seed(seed)

prompt = product_prompts["shoe"]

marketing_image = diffusion_pipeline(
    prompt=prompt,
    negative_prompt=negative_prompt,
    guidance_scale=7.5,
    generator=generator
).images[0]

# Saves the Day 15 generated marketing image.
marketing_image.save("models/marketing_product_image.png")


###DAY 16

# Creates product image variations and a short promo video using Diffusers.
from diffusers import StableDiffusionImg2ImgPipeline, DiffusionPipeline
from PIL import Image
import torch

# Loads the Day 15 Stable Diffusion model for image-to-image generation.
img2img_pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

# Loads and prepares a catalog product image.
init_image = Image.open("data/product_image.jpg").convert("RGB")
init_image = init_image.resize((512, 512))

prompt = "professional retail product photo, modern style, studio lighting, clean background"
negative_prompt = "blurry, distorted, low quality, watermark, text"

# Creates product variations using different strengths and guidance values.
variations = []

settings = [
    (0.3, 7.0),
    (0.5, 7.5),
    (0.7, 8.0)
]

for i, (strength, guidance) in enumerate(settings):

    generator = torch.Generator(device="cuda").manual_seed(42)

    variation = img2img_pipeline(
        prompt=prompt,
        negative_prompt=negative_prompt,
        image=init_image,
        strength=strength,
        guidance_scale=guidance,
        generator=generator
    ).images[0]

    variation.save(f"models/product_variation_{i + 1}.png")
    variations.append(variation)

# Loads a pretrained image-to-video diffusion pipeline.
video_pipeline = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt",
    torch_dtype=torch.float16,
    variant="fp16"
).to("cuda")

# Generates short promotional video frames from the selected product variation.
video_result = video_pipeline(
    image=variations[1],
    num_frames=25,
    decode_chunk_size=8
)

video_frames = video_result.frames[0]

# Exports the generated frames as a short animated promo clip.
video_frames[0].save(
    "models/product_promo.gif",
    save_all=True,
    append_images=video_frames[1:],
    duration=100,
    loop=0
)


###DAY 17
# Adds text-to-speech replies and CLIP-based text and image product search.
from transformers import pipeline, CLIPModel, CLIPProcessor
from PIL import Image
import torch
import numpy as np
import wave
import os

# Loads the Hugging Face text-to-speech model.
tts_model = pipeline(
    "text-to-speech",
    model="microsoft/speecht5_tts"
)

# Converts a support reply into a voice file.
def create_voice_reply(reply_text, output_file="models/support_reply.wav"):
    speech = tts_model(reply_text)

    audio = speech["audio"]
    sampling_rate = speech["sampling_rate"]

    audio = np.int16(
        audio / np.max(np.abs(audio)) * 32767
    )

    with wave.open(output_file, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(sampling_rate)
        file.writeframes(audio.tobytes())

# Loads the pretrained CLIP model and processor.
clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
)

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

# Loads catalog images and their product descriptions.
catalog_data = [
    {
        "image": "data/catalog/shoe.jpg",
        "description": "modern sports shoe"
    },
    {
        "image": "data/catalog/shirt.jpg",
        "description": "casual cotton shirt"
    },
    {
        "image": "data/catalog/bag.jpg",
        "description": "stylish retail handbag"
    }
]

catalog_images = [
    Image.open(product["image"]).convert("RGB")
    for product in catalog_data
]

catalog_text = [
    product["description"]
    for product in catalog_data
]

# Creates normalized CLIP embeddings for catalog images.
image_inputs = clip_processor(
    images=catalog_images,
    return_tensors="pt"
)

with torch.no_grad():
    catalog_image_embeddings = clip_model.get_image_features(
        **image_inputs
    )

catalog_image_embeddings = (
    catalog_image_embeddings /
    catalog_image_embeddings.norm(dim=1, keepdim=True)
)

# Creates normalized CLIP embeddings for catalog descriptions.
text_inputs = clip_processor(
    text=catalog_text,
    padding=True,
    return_tensors="pt"
)

with torch.no_grad():
    catalog_text_embeddings = clip_model.get_text_features(
        **text_inputs
    )

catalog_text_embeddings = (
    catalog_text_embeddings /
    catalog_text_embeddings.norm(dim=1, keepdim=True)
)

# Finds the most similar product using a text description.
def search_by_text(query):
    query_inputs = clip_processor(
        text=[query],
        padding=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        query_embedding = clip_model.get_text_features(
            **query_inputs
        )

    query_embedding = (
        query_embedding /
        query_embedding.norm(dim=1, keepdim=True)
    )

    similarity = query_embedding @ catalog_image_embeddings.T
    best_index = similarity.argmax().item()

    return catalog_data[best_index]

# Finds the most similar product using an image.
def search_by_image(image_path):
    query_image = Image.open(image_path).convert("RGB")

    query_inputs = clip_processor(
        images=query_image,
        return_tensors="pt"
    )

    with torch.no_grad():
        query_embedding = clip_model.get_image_features(
            **query_inputs
        )

    query_embedding = (
        query_embedding /
        query_embedding.norm(dim=1, keepdim=True)
    )

    similarity = query_embedding @ catalog_text_embeddings.T
    best_index = similarity.argmax().item()

    return catalog_data[best_index]

# Connects the Day 14 support chatbot response to the voice module.
def voice_support(customer_question):
    reply = support_chatbot(customer_question)
    create_voice_reply(reply)
    return reply


###DAY 18
# Builds and saves a searchable product and policy knowledge base using embeddings and FAISS.
import json
import faiss
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# Loads product metadata.
products_df = pd.read_csv(
    "data/styles.csv",
    on_bad_lines="skip"
)

# Converts each product into a document with metadata.
documents = []

for _, row in products_df.dropna(subset=["productDisplayName"]).iterrows():
    product_text = (
        f"Product: {row.get('productDisplayName', '')}. "
        f"Category: {row.get('masterCategory', '')}. "
        f"Subcategory: {row.get('subCategory', '')}. "
        f"Article type: {row.get('articleType', '')}. "
        f"Colour: {row.get('baseColour', '')}. "
        f"Usage: {row.get('usage', '')}."
    )

    documents.append(
        Document(
            page_content=product_text,
            metadata={
                "source": "product_catalog",
                "product_id": str(row.get("id", ""))
            }
        )
    )

# Loads the store policy and FAQ document.
with open("data/product_policy.txt", "r", encoding="utf-8") as file:
    policy_text = file.read()

documents.append(
    Document(
        page_content=policy_text,
        metadata={"source": "policy_faq"}
    )
)

# Splits the documents into small overlapping chunks.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

# Creates sentence embeddings for every chunk.
embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

chunk_texts = [
    chunk.page_content
    for chunk in chunks
]

chunk_embeddings = embedding_model.encode(
    chunk_texts,
    convert_to_numpy=True,
    normalize_embeddings=True
).astype("float32")

# Stores the embeddings in a FAISS vector index.
vector_index = faiss.IndexFlatIP(
    chunk_embeddings.shape[1]
)

vector_index.add(chunk_embeddings)

# Saves the FAISS index.
faiss.write_index(
    vector_index,
    "models/retailmind_knowledge.index"
)

# Saves the chunk text and metadata.
chunk_data = [
    {
        "text": chunk.page_content,
        "metadata": chunk.metadata
    }
    for chunk in chunks
]

with open(
    "models/retailmind_knowledge.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        chunk_data,
        file,
        indent=4
    )

# Searches the knowledge base and returns the most relevant chunks.
def semantic_search(query, top_k=3):
    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    scores, indexes = vector_index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, index in zip(scores[0], indexes[0]):
        results.append({
            "text": chunk_data[index]["text"],
            "metadata": chunk_data[index]["metadata"],
            "score": float(score)
        })

    return results

# Tests semantic retrieval with a sample customer question.
sample_results = semantic_search(
    "What is the return policy?"
)


###DAY 19

# Builds a grounded RAG assistant using the Day 18 knowledge base.
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# Loads the LLM using the API key from the environment.
rag_llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# Creates a prompt that allows answers only from retrieved context.
rag_prompt = ChatPromptTemplate.from_template(
    """
You are the RetailMind support assistant.

Answer the question using only the provided context.
If the answer is not available in the context, say:
"I could not find this information in the knowledge base."

Include the source names used in the answer.

Context:
{context}

Question:
{question}

Answer:
"""
)

# Connects the grounded prompt to the LLM.
rag_chain = rag_prompt | rag_llm

# Retrieves supporting passages and generates a grounded answer.
def rag_assistant(question, top_k=3):
    retrieved_results = semantic_search(
        question,
        top_k=top_k
    )

    context_parts = []

    for result in retrieved_results:
        source = result["metadata"].get("source", "unknown")

        context_parts.append(
            f"Source: {source}\n"
            f"Passage: {result['text']}"
        )

    context = "\n\n".join(context_parts)

    response = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": response.content,
        "supporting_passages": retrieved_results
    }

# Tests the grounded assistant with a sample question.
rag_result = rag_assistant(
    "What is the return policy?"
)

print("Answer:")
print(rag_result["answer"])

print("\nSupporting Passages:")

for passage in rag_result["supporting_passages"]:
    print("Source:", passage["metadata"].get("source"))
    print("Text:", passage["text"])
    print()

# Replaces the Day 14 chatbot with the grounded RAG assistant.
def support_chatbot(customer_question):
    result = rag_assistant(customer_question)
    return result["answer"]



###DAY 20

# Adds hybrid retrieval, cross-encoder re-ranking and RAGAS evaluation.
import re
from openai import AsyncOpenAI
from sentence_transformers import CrossEncoder
from ragas.llms import llm_factory
from ragas.embeddings.base import embedding_factory
from ragas.metrics.collections import Faithfulness, AnswerRelevancy

# Loads the cross-encoder model used to re-rank retrieved passages.
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Searches chunks using simple keyword matching.
def keyword_search(query, top_k=5):
    query_words = set(re.findall(r"\w+", query.lower()))
    results = []

    for chunk in chunk_data:
        chunk_words = set(re.findall(r"\w+", chunk["text"].lower()))
        score = len(query_words.intersection(chunk_words))

        if score > 0:
            results.append({
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "keyword_score": score
            })

    results.sort(
        key=lambda result: result["keyword_score"],
        reverse=True
    )

    return results[:top_k]

# Combines vector and keyword search results.
def hybrid_search(query, top_k=5):
    vector_results = semantic_search(query, top_k=top_k)
    keyword_results = keyword_search(query, top_k=top_k)

    merged_results = {}

    for result in vector_results + keyword_results:
        merged_results[result["text"]] = result

    return list(merged_results.values())

# Re-ranks the hybrid search results and returns the best passages.
def advanced_search(query, top_k=3):
    candidates = hybrid_search(query, top_k=5)

    if not candidates:
        return []

    pairs = [
        [query, result["text"]]
        for result in candidates
    ]

    scores = reranker.predict(pairs)

    for result, score in zip(candidates, scores):
        result["rerank_score"] = float(score)

    candidates.sort(
        key=lambda result: result["rerank_score"],
        reverse=True
    )

    return candidates[:top_k]

# Generates a grounded answer using the re-ranked passages.
def advanced_rag_assistant(question, top_k=3):
    retrieved_results = advanced_search(
        question,
        top_k=top_k
    )

    context_parts = []

    for result in retrieved_results:
        source = result["metadata"].get("source", "unknown")

        context_parts.append(
            f"Source: {source}\n"
            f"Passage: {result['text']}"
        )

    context = "\n\n".join(context_parts)

    response = rag_chain.invoke({
        "context": context,
        "question": question
    })

    return {
        "answer": response.content,
        "supporting_passages": retrieved_results
    }

# Creates a small evaluation set for the knowledge base.
evaluation_questions = [
    "What is the return policy?",
    "How can a customer request a refund?",
    "What products are available for casual use?",
    "Which products are available in black?",
    "What should a customer do if a product is damaged?"
]

# Configures the RAGAS judge model and embedding model.
ragas_client = AsyncOpenAI()

ragas_llm = llm_factory(
    "gpt-4o-mini",
    client=ragas_client
)

ragas_embeddings = embedding_factory(
    "openai",
    model="text-embedding-3-small",
    client=ragas_client
)

faithfulness_metric = Faithfulness(
    llm=ragas_llm
)

relevancy_metric = AnswerRelevancy(
    llm=ragas_llm,
    embeddings=ragas_embeddings
)

# Evaluates one RAG assistant using faithfulness and answer relevancy.
async def evaluate_rag(assistant_function):
    scores = []

    for question in evaluation_questions:
        result = assistant_function(question)

        contexts = [
            passage["text"]
            for passage in result["supporting_passages"]
        ]

        faithfulness_result = await faithfulness_metric.ascore(
            user_input=question,
            response=result["answer"],
            retrieved_contexts=contexts
        )

        relevancy_result = await relevancy_metric.ascore(
            user_input=question,
            response=result["answer"]
        )

        scores.append({
            "question": question,
            "faithfulness": faithfulness_result.value,
            "answer_relevancy": relevancy_result.value
        })

    return pd.DataFrame(scores)

# Compares the Day 19 baseline with the Day 20 advanced RAG pipeline.
baseline_scores = await evaluate_rag(rag_assistant)
advanced_scores = await evaluate_rag(advanced_rag_assistant)

print("Day 19 Baseline Scores:")
print(baseline_scores[["faithfulness", "answer_relevancy"]].mean())

print("\nDay 20 Advanced RAG Scores:")
print(advanced_scores[["faithfulness", "answer_relevancy"]].mean())

# Saves the Day 20 evaluation results.
baseline_scores.to_csv(
    "models/day19_rag_scores.csv",
    index=False
)

advanced_scores.to_csv(
    "models/day20_rag_scores.csv",
    index=False
)

# Replaces the previous assistant with the advanced RAG assistant.
def support_chatbot(customer_question):
    result = advanced_rag_assistant(customer_question)
    return result["answer"]



###DAY 21


# Imports the Day 21 tools for building an AI agent.
from langchain.agents import create_agent
from langchain_core.tools import tool

# Loads the Online Retail II transactions dataset.
orders_df = pd.read_excel("data/online_retail_II.xlsx")

# Removes missing order and product IDs.
orders_df = orders_df.dropna(subset=["Invoice", "StockCode"])

orders_df["Invoice"] = orders_df["Invoice"].astype(str)
orders_df["StockCode"] = orders_df["StockCode"].astype(str)

# Creates a tool to look up orders using invoice numbers.
@tool
def check_order_status(invoice_number: str) -> str:
    """Look up an order using its invoice number."""

    order = orders_df[
        orders_df["Invoice"] == invoice_number
    ]

    if order.empty:
        return "Order not found."

    products = order["Description"].dropna().unique().tolist()

    return (
        f"Order: {invoice_number}\n"
        f"Products: {', '.join(products)}\n"
        f"Order Date: {order['InvoiceDate'].iloc[0]}\n"
        "Delivery status is not available in the dataset."
    )

# Creates a tool to check product inventory using stock codes.
@tool
def check_inventory(stock_code: str) -> str:
    """Look up recorded product quantities using a stock code."""

    product = orders_df[
        orders_df["StockCode"] == stock_code
    ]

    if product.empty:
        return "Product not found."

    quantity = product["Quantity"].sum()

    return (
        f"Product: {product['Description'].iloc[0]}\n"
        f"Stock Code: {stock_code}\n"
        f"Net Recorded Quantity: {quantity}\n"
        "Current inventory availability is not available in the dataset."
    )

# Creates a tool to answer product and policy questions using Day 20 RAG.
@tool
def search_knowledge_base(question: str) -> str:
    """Answer product, store policy and FAQ questions using the knowledge base."""

    result = advanced_rag_assistant(question)

    return result["answer"]

# Creates an agent that selects the correct tool for each question.
retail_agent = create_agent(
    model=rag_llm,
    tools=[
        check_order_status,
        check_inventory,
        search_knowledge_base
    ],
    system_prompt=(
        "You are the RetailMind customer support assistant. "
        "Use tools to answer order, inventory and policy questions. "
        "Use multiple tools when needed. "
        "Never invent order status, delivery status or inventory availability. "
        "If information is unavailable, clearly say so."
    )
)

# Runs the agent using the customer's question.
def agent_support(question):
    result = retail_agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    return result["messages"][-1].content

# Tests the agent with order, inventory and policy questions.
print(agent_support("Check order 489434"))

print(agent_support("Check inventory for stock code 85048"))

print(agent_support("What is the return policy?"))

# Tests a question requiring multiple tools.
print(
    agent_support(
        "Check order 489434 and inventory for stock code 85048"
    )
)

# Connects the Day 21 agent to the existing support chatbot.
def support_chatbot(customer_question):
    return agent_support(customer_question)



###DAY 22


# Imports LangGraph tools for multi-agent orchestration.
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# Defines shared state for the agents.
class RetailState(TypedDict):
    question: str
    tasks: list[str]
    results: list[str]
    answer: str

# Creates a supervisor to decide which agents are needed.
def supervisor(state: RetailState):
    response = rag_llm.invoke(
        "Choose the agents needed to answer this request. "
        "Available agents: support, order, inventory. "
        "Return only agent names separated by commas. "
        "Use multiple agents when necessary.\n\n"
        f"Request: {state['question']}"
    )

    tasks = [
        task.strip().lower()
        for task in response.content.split(",")
        if task.strip().lower() in ["support", "order", "inventory"]
    ]

    return {
        "tasks": list(dict.fromkeys(tasks)) or ["support"],
        "results": []
    }

# Routes the workflow to the next required agent.
def route_agent(state: RetailState):
    if not state["tasks"]:
        return "finalize"

    return state["tasks"][0]

# Uses the RAG assistant for product and policy questions.
def support_agent(state: RetailState):
    result = advanced_rag_assistant(state["question"])

    return {
        "results": state["results"] + [result["answer"]],
        "tasks": state["tasks"][1:]
    }

# Uses the order lookup tool for order questions.
def order_agent(state: RetailState):
    response = rag_llm.bind_tools([check_order_status]).invoke(
        "Use the order lookup tool for this request. "
        "Do not invent an invoice number.\n\n"
        f"{state['question']}"
    )

    results = []

    for call in response.tool_calls:
        if call["name"] == "check_order_status":
            results.append(
                check_order_status.invoke(call["args"])
            )

    return {
        "results": state["results"] + (results or ["Order information unavailable."]),
        "tasks": state["tasks"][1:]
    }

# Uses the inventory lookup tool for inventory questions.
def inventory_agent(state: RetailState):
    response = rag_llm.bind_tools([check_inventory]).invoke(
        "Use the inventory lookup tool for this request. "
        "Do not invent a stock code.\n\n"
        f"{state['question']}"
    )

    results = []

    for call in response.tool_calls:
        if call["name"] == "check_inventory":
            results.append(
                check_inventory.invoke(call["args"])
            )

    return {
        "results": state["results"] + (results or ["Inventory information unavailable."]),
        "tasks": state["tasks"][1:]
    }

# Combines the agent results into one final answer.
def finalize(state: RetailState):
    response = rag_llm.invoke(
        "Answer the customer using only these verified tool results. "
        "Do not invent missing information.\n\n"
        f"Question: {state['question']}\n"
        f"Results: {state['results']}"
    )

    return {"answer": response.content}

# Builds the multi-agent workflow graph.
workflow = StateGraph(RetailState)

workflow.add_node("supervisor", supervisor)
workflow.add_node("support", support_agent)
workflow.add_node("order", order_agent)
workflow.add_node("inventory", inventory_agent)
workflow.add_node("finalize", finalize)

workflow.add_edge(START, "supervisor")

workflow.add_conditional_edges(
    "supervisor",
    route_agent
)

for agent_name in ["support", "order", "inventory"]:
    workflow.add_conditional_edges(
        agent_name,
        route_agent
    )

workflow.add_edge("finalize", END)

# Compiles the Day 22 multi-agent workflow.
retail_workflow = workflow.compile()

# Runs the workflow for customer support requests.
def multi_agent_support(question):
    result = retail_workflow.invoke({
        "question": question,
        "tasks": [],
        "results": [],
        "answer": ""
    })

    return result["answer"]

# Tests a request involving order and inventory agents.
print(
    multi_agent_support(
        "Check order 489434 and inventory for stock code 85048"
    )
)

# Connects the multi-agent workflow to the existing support chatbot.
def support_chatbot(customer_question):
    return multi_agent_support(customer_question)