import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import matplotlib.pyplot as plt
import os
import csv

# Parameters
IMG_SIZE = 88  # Input image size for the CNN
BATCH_SIZE = 32
EPOCHS = 100  # Increased epochs to allow for better learning
CLASSES = 26  # For A-Z in sign language

# Ensure the "model" folder exists
model_folder = "Model"
os.makedirs(model_folder, exist_ok=True)

# Load Data from "data" folder
data_folder = "Data"

# Data augmentation
train_data_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2  # Split 20% of data for validation
)

train_generator = train_data_gen.flow_from_directory(
    data_folder,  # Load data from the "data" folder
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

validation_generator = train_data_gen.flow_from_directory(
    data_folder,  # Validation data from the "data" folder
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# Base CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(CLASSES, activation='softmax')  # Output layer
])

# Compile the Model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,  # Stop training after 5 epochs with no improvement
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,  # Reduce learning rate by half
    patience=3,  # Wait 3 epochs before reducing LR
    min_lr=1e-5  # Minimum learning rate
)

checkpoint = ModelCheckpoint(
    os.path.join(model_folder, "best_model.h5"),  # Save best model as .h5
    monitor='val_accuracy',
    save_best_only=True,
    save_format='h5'
)

# Train the Model
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,  # Allow up to 20 epochs
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_steps=validation_generator.samples // BATCH_SIZE,
    callbacks=[early_stopping, reduce_lr, checkpoint]
)

# Evaluate the Model
loss, accuracy = model.evaluate(validation_generator)
print(f"Validation Accuracy: {accuracy * 100:.2f}%")

# Plot Training History
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.show()

# Save Class Indices to CSV
class_indices = train_generator.class_indices
class_indices_path = os.path.join(model_folder, "class_indices.csv")

with open(class_indices_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Class", "Index"])  # Header
    for class_name, class_index in class_indices.items():
        writer.writerow([class_name, class_index])

print(f"Class indices saved successfully at: {class_indices_path}")