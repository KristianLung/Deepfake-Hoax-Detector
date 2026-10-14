# train.py
# Deepfake image detector — two-stage fine-tuning
# Dataset: 140k Real and Fake Faces (Kaggle)

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import Xception
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.optimizers import Adam

# ---------- GPU MEMORY CONFIG ----------
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("GPU memory growth enabled")
    except RuntimeError as e:
        print(e)

# ---------- CONFIG ----------
IMG_SIZE = 224
BATCH_SIZE = 16
STAGE1_EPOCHS = 3       # frozen backbone
STAGE2_EPOCHS = 7       # fine-tune top layers
LR_STAGE1 = 1e-4
LR_STAGE2 = 1e-5        # 10x smaller for fine-tuning
TRAIN_DIR = "data/train"
VAL_DIR = "data/test"
MODEL_SAVE_PATH = "models/deepfake_xception.h5"

# ---------- CHECK GPU ----------
print("TensorFlow version:", tf.__version__)
print("GPU available:", tf.config.list_physical_devices('GPU'))

# ---------- DATA PIPELINE ----------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print("Class indices:", train_gen.class_indices)

# ---------- BUILD MODEL ----------
base_model = Xception(
    weights='imagenet',
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# Start with frozen backbone
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.2)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# ---------- CALLBACKS ----------
callbacks = [
    ModelCheckpoint(
        MODEL_SAVE_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=3,
        restore_best_weights=True,
        verbose=1
    )
]

# =========================================================
# STAGE 1 — Train classifier head with frozen backbone
# =========================================================
print("\n" + "=" * 60)
print("STAGE 1: Training classifier head (frozen backbone)")
print("=" * 60)

model.compile(
    optimizer=Adam(learning_rate=LR_STAGE1),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
)

model.summary()

history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=STAGE1_EPOCHS,
    callbacks=callbacks
)

# =========================================================
# STAGE 2 — Fine-tune top layers of the backbone
# =========================================================
print("\n" + "=" * 60)
print("STAGE 2: Fine-tuning top layers of Xception")
print("=" * 60)

base_model.trainable = True

# Freeze all layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Recompile with a much smaller learning rate
model.compile(
    optimizer=Adam(learning_rate=LR_STAGE2),
    loss='binary_crossentropy',
    metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=STAGE2_EPOCHS,
    callbacks=callbacks
)

# ---------- EVALUATE ----------
print("\nFinal evaluation on validation set:")
results = model.evaluate(val_gen)
for name, value in zip(model.metrics_names, results):
    print(f"{name}: {value:.4f}")

print(f"\nBest model saved to: {MODEL_SAVE_PATH}")