import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import os

# =========================================================
# CONFIG
# =========================================================
IMAGE_SIZE = (300, 300)
BATCH_SIZE = 8
EPOCHS_FROZEN = 10
EPOCHS_FINETUNE = 30
DATASET_PATH = "Final_Data"   # Make sure this matches your folder
MODEL_NAME = "best_dr_model.h5"

train_dir = os.path.join(DATASET_PATH, "train")
val_dir = os.path.join(DATASET_PATH, "val")
test_dir = os.path.join(DATASET_PATH, "test")

# =========================================================
# DATA AUGMENTATION
# =========================================================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.30,
    shear_range=0.1,
    width_shift_range=0.15,
    height_shift_range=0.15,
    brightness_range=[0.7, 1.3],
    horizontal_flip=True,
    fill_mode='nearest'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

val_gen = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

test_gen = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# =========================================================
# CLASS WEIGHTS (Critical for imbalanced DR datasets)
# =========================================================
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights = dict(enumerate(class_weights))
print("\nClass Weights:", class_weights)

# =========================================================
# MODEL (EfficientNetB3)
# =========================================================
base_model = EfficientNetB3(
    include_top=False,
    weights="imagenet",
    input_shape=IMAGE_SIZE + (3,)
)

# Freeze base for phase 1
base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(512, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(train_gen.num_classes, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =========================================================
# CALLBACKS
# =========================================================
checkpoint = ModelCheckpoint(MODEL_NAME, monitor="val_accuracy", save_best_only=True)
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
lr_scheduler = ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7)

# =========================================================
# TRAIN PHASE 1 – Frozen base
# =========================================================
print("\n===== TRAINING PHASE 1 (Frozen base) =====\n")
model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_FROZEN,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, lr_scheduler]
)

# =========================================================
# TRAIN PHASE 2 – Unfreeze and Fine-tune
# =========================================================
print("\n===== TRAINING PHASE 2 (Fine-tuning) =====\n")
base_model.trainable = True

# Optional: only unfreeze last few layers
fine_tune_at = 300
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS_FINETUNE,
    class_weight=class_weights,
    callbacks=[checkpoint, early_stop, lr_scheduler]
)

# =========================================================
# EVALUATE
# =========================================================
print("\nEvaluating on Test Set...\n")
loss, acc = model.evaluate(test_gen)
print(f"Final Test Accuracy: {acc * 100:.2f}%")
