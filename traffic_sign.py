import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

data = []
labels = []
classes = 43
cur_path = os.getcwd()

# 1. DATA LOADING (GTSRB Dataset)
print("Loading dataset...")
for i in range(classes):
    path = os.path.join(cur_path, 'train', str(i))
    images = os.listdir(path)
    for a in images:
        try:
            image = Image.open(path + '\\' + a)
            image = image.resize((30, 30))
            image = np.array(image)
            data.append(image)
            labels.append(i)
        except:
            print(f"Error loading image in class {i}")

data = np.array(data)
labels = np.array(labels)

# 2. PREPROCESSING: NORMALIZATION (Increases Accuracy)
data = data.astype('float32') / 255 

X_train, X_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, random_state=42)
y_train = to_categorical(y_train, 43)
y_test = to_categorical(y_test, 43)

# 3. DATA AUGMENTATION (Guidelines Requirement for Robustness)
aug = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.15,
    fill_mode="nearest"
)

# 4. CNN ALGORITHM (Conv2D + MaxPooling + Dense)
model = Sequential()
model.add(Conv2D(filters=32, kernel_size=(5,5), activation='relu', input_shape=X_train.shape[1:]))
model.add(Conv2D(filters=32, kernel_size=(5,5), activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(rate=0.25))
model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
model.add(Conv2D(filters=64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPool2D(pool_size=(2, 2)))
model.add(Dropout(rate=0.25))
model.add(Flatten())
model.add(Dense(256, activation='relu'))
model.add(Dropout(rate=0.5))
model.add(Dense(43, activation='softmax'))

# 5. COMPILATION
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# 6. TRAINING (20 Epochs for >95% Accuracy)
print("Starting training...")
history = model.fit(aug.flow(X_train, y_train, batch_size=32), 
                    epochs=20, 
                    validation_data=(X_test, y_test))

# 7. SAVE THE TRAINED MODEL
model.save("my_model.h5")
print("Model saved as my_model.h5")

# 8. TEST EVALUATION
print("Running final test evaluation...")
y_test_csv = pd.read_csv('Test.csv')
test_labels = y_test_csv["ClassId"].values
imgs = y_test_csv["Path"].values

data_test = []
for img in imgs:
    image = Image.open(img)
    image = image.resize((30, 30))
    data_test.append(np.array(image))

X_test_final = np.array(data_test).astype('float32') / 255
pred_probs = model.predict(X_test_final) 
pred = np.argmax(pred_probs, axis=1)

from sklearn.metrics import accuracy_score
print("Final Accuracy on Test Data:", accuracy_score(test_labels, pred))

plt.figure(0)
plt.plot(history.history['accuracy'], label='training accuracy')
plt.plot(history.history['val_accuracy'], label='val accuracy')
plt.title('Accuracy')
plt.xlabel('epochs')
plt.ylabel('accuracy')
plt.legend()
plt.show()

import matplotlib.pyplot as plt

# Plotting the Loss Trend
plt.figure(0)
plt.plot(history.history['loss'], label='training loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.title('Loss')
plt.xlabel('epochs')
plt.ylabel('loss')
plt.legend()
plt.show()