# ✈️ Aircraft Damage Detection & Image Understanding

A deep learning computer vision project for identifying **aircraft surface damage** from images and generating natural-language descriptions using **TensorFlow, Keras, and BLIP**.

The project combines a CNN-based binary image classification workflow with a pretrained vision-language model to demonstrate both **visual classification** and **image-to-text generation**.

## 📌 Project Overview

Aircraft inspections rely on accurately identifying structural and surface damage. This project explores how deep learning can assist with image-based damage analysis by classifying aircraft images into two categories:

* **Dent**
* **Crack**

The project also incorporates a pretrained **BLIP (Bootstrapping Language-Image Pre-training)** model to generate captions and summaries describing aircraft damage images.

The overall workflow includes:

1. Image preprocessing
2. Dataset generation
3. CNN model construction
4. Model training and validation
5. Performance visualization
6. Classification of unseen test images
7. BLIP-based image captioning and summarization

## 🧠 Model Workflow

### 1. Image Preprocessing

Images are loaded and preprocessed using Keras `ImageDataGenerator`.

Pixel values are normalized from the standard `0–255` range to `0–1`.

```python
train_datagen = ImageDataGenerator(rescale=1./255)
valid_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)
```

Separate generators are used for the:

* Training dataset
* Validation dataset
* Testing dataset

Binary labels are used because the model distinguishes between two damage categories.

### 2. Aircraft Damage Classification

A deep learning image-classification model is trained to identify whether an aircraft image contains a **dent or crack**.

The model is compiled using:

```python
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
```

The key configuration includes:

| Component         | Configuration               |
| ----------------- | --------------------------- |
| Task              | Binary image classification |
| Classes           | Dent / Crack                |
| Optimizer         | Adam                        |
| Learning Rate     | 0.0001                      |
| Loss Function     | Binary Cross-Entropy        |
| Evaluation Metric | Accuracy                    |

### 3. Model Training

The model is trained using the training image generator while its ability to generalize is measured using a separate validation dataset.

```python
history = model.fit(
    train_generator,
    epochs=n_epochs,
    validation_data=valid_generator
)
```

Training history is recorded so that model performance can be evaluated across epochs.

## 📈 Model Evaluation

Training and validation **accuracy** and **loss** are visualized to understand how the model learns over time.

Example accuracy visualization:

```python
plt.figure(figsize=(5, 5))

plt.plot(train_history["accuracy"], label="Training Accuracy")
plt.plot(train_history["val_accuracy"], label="Validation Accuracy")

plt.title("Accuracy Curve")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")

plt.legend()
plt.show()
```

Comparing training and validation performance helps identify potential issues such as **overfitting or underfitting**.

The trained model is also evaluated on previously unseen images from the test dataset.

## 🤖 BLIP Image Captioning & Summarization

In addition to image classification, the project uses a pretrained **BLIP vision-language model** to generate natural-language information from aircraft images.

A custom Keras layer integrates the BLIP processor and model into the workflow.

```python
class BlipCaptionSummaryLayer(tf.keras.layers.Layer):
    def __init__(self, processor, model, **kwargs):
        super().__init__(**kwargs)
        self.processor = processor
        self.model = model
```

A helper function provides a simple interface for generating either a **caption** or a more descriptive **summary**.

```python
def generate_text(image_path, task):
    blip_layer = BlipCaptionSummaryLayer(processor, model)
    output = blip_layer(image_path, task)
    return output
```

The task can then be selected using:

```python
caption = generate_text(
    image_path,
    tf.constant("caption")
)
```

or:

```python
summary = generate_text(
    image_path,
    tf.constant("summary")
)
```

This extends the project beyond traditional classification by incorporating **vision-language AI**.

## 🛠️ Technologies Used

* **Python**
* **TensorFlow**
* **Keras**
* **Convolutional Neural Networks**
* **ImageDataGenerator**
* **Matplotlib**
* **Pillow (PIL)**
* **Hugging Face Transformers**
* **BLIP**
* **Computer Vision**
* **Deep Learning**

## 📂 Repository Structure

```text
aircraft-damage-detection-deep-learning/
│
├── README.md
├── aircraft_damage_detection.ipynb
├── requirements.txt
│
├── images/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   └── prediction_example.png
│
└── .gitignore
```

## 🚀 Running the Project

Clone the repository:

```bash
git clone <repository-url>
cd aircraft-damage-detection-deep-learning
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Then launch Jupyter:

```bash
jupyter notebook
```

Open:

```text
aircraft_damage_detection.ipynb
```

The image dataset must be available locally using the directory structure expected by the notebook.

## 🎯 Key Concepts Demonstrated

This project demonstrates practical experience with:

* Building deep learning workflows with TensorFlow and Keras
* Binary image classification
* CNN-based computer vision
* Image preprocessing and dataset generators
* Training and validation workflows
* Accuracy and loss analysis
* Testing models on unseen data
* Custom Keras layers
* Pretrained vision-language models
* BLIP image captioning
* Image summarization
* Integrating computer vision with generative AI

## 📚 Course Context

This project was completed as part of **IBM's Introduction to Deep Learning & Neural Networks with Keras** course offered through Coursera.

The project provided hands-on experience applying neural networks and modern computer vision techniques to an aircraft damage detection use case.

## ⚠️ Disclaimer

This project is intended for **educational and portfolio purposes**.

Model predictions and BLIP-generated descriptions may be inaccurate and should **not be used for real-world aircraft inspection, maintenance, safety, or airworthiness decisions**.

## 👤 Author

**Nikhil Kamath**

B.S. Applied Statistics
University of Central Florida

Interests: Data Analytics • Machine Learning • Artificial Intelligence • Computer Vision
