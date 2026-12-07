
import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models # type: ignore
from tensorflow.keras.applications import MobileNetV2 # type: ignore

# Dataset location
DATASET_DIR = r"C:\Users\molle\Downloads\Real_AI_Leaf_Disease_Jupyter\dataset"

# Image settings
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 5

# Load training and validation datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    os.path.join(DATASET_DIR, "val"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Number of classes:", num_classes)
print("Classes:", class_names)

# Improve dataset loading speed
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# Build MobileNetV2 model
base_model = MobileNetV2(
    input_shape=(160, 160, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

model = models.Sequential([
    layers.Input(shape=(160, 160, 3)),
    layers.Rescaling(1.0 / 127.5, offset=-1),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Train model
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# Save model and class names
model.save("leaf_disease_model.keras")

with open("class_names.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=4)

print("\nTraining completed!")
print("Model saved as leaf_disease_model.keras")
print("Class names saved as class_names.json")
