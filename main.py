# Cell 1: imports & settings
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import random
import os
from tensorflow.keras import layers, models
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns   # for nice confusion matrix plot

# Reproducibility (optional)
seed = 42
random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)

print("TensorFlow version:", tf.__version__)
# Cell 2: load EMNIST letters
# Note: tf.keras.datasets.emnist is not available in all TF builds.
# If this fails, use the alternative loader provided below this cell.
try:
    (train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.emnist.load_data(split='letters')
except Exception as e:
    print("Direct loader failed:", e)
    # Alternative: use tensorflow_datasets if available
    import tensorflow_datasets as tfds
    ds_train = tfds.load('emnist/letters', split='train[:85%]', as_supervised=True)
    ds_test  = tfds.load('emnist/letters', split='train[85%:]', as_supervised=True)
    def ds_to_numpy(ds):
        imgs, lbls = [], []
        for im, lb in tfds.as_numpy(ds):
            imgs.append(im)
            lbls.append(lb)
        return np.array(imgs), np.array(lbls)
    train_images, train_labels = ds_to_numpy(ds_train)
    test_images,  test_labels  = ds_to_numpy(ds_test)

print("Train images:", train_images.shape, "Train labels:", train_labels.shape)
print("Test  images:", test_images.shape,  "Test  labels:", test_labels.shape)
# Cell 3: preprocessing
# EMNIST letters labels are 1..26 -> make them 0..25
train_labels = train_labels - 1
test_labels  = test_labels  - 1

# Normalize to [0,1]
train_images = train_images.astype('float32') / 255.0
test_images  = test_images.astype('float32')  / 255.0

# Ensure shape (N,28,28,1)
train_images = np.expand_dims(train_images, -1)
test_images  = np.expand_dims(test_images, -1)

print("After preprocess, shapes:", train_images.shape, test_images.shape)
# Cell 4: build model
model = models.Sequential([
    layers.Input(shape=(28,28,1)),
    layers.Conv2D(32, (3,3), activation='relu', name='conv2d_1'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu', name='conv2d_2'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(26, activation='softmax')   # 26 letters
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()
# Cell 5: train (use epochs=5 first; increase if you have time)
epochs = 5
history = model.fit(train_images, train_labels,
                    validation_data=(test_images, test_labels),
                    epochs=epochs, batch_size=128)
# Cell 6: save model
model_path = "/content/emnist_letters_cnn.h5"
model.save(model_path)
print("Saved model to", model_path)
# Cell 7: evaluate & plots
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"Test accuracy: {test_acc*100:.2f}%   Test loss: {test_loss:.4f}")

# Accuracy plot
plt.figure(figsize=(8,4))
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

# Loss plot
plt.figure(figsize=(8,4))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.title('Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()
# Cell 8: confusion matrix + per-class report
preds = np.argmax(model.predict(test_images), axis=1)
cm = confusion_matrix(test_labels, preds)

plt.figure(figsize=(10,8))
sns.heatmap(cm, cmap='Blues', cbar=True)
plt.title("Confusion Matrix (raw counts)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# Print short classification report for top/bottom classes
print(classification_report(test_labels, preds, digits=3))
# Cell 9: label mapping (0->A, 1->B, ..., 25->Z)
def idx_to_char(idx):
    return chr(ord('A') + idx)

# quick check
print("Example mapping: 0 ->", idx_to_char(0), " 25 ->", idx_to_char(25))
# Cell 10: single image demo
i = random.randint(0, len(test_images)-1)
img = test_images[i]
true_label = test_labels[i]

pred = model.predict(np.expand_dims(img, 0))
pred_idx = np.argmax(pred[0])
pred_char = idx_to_char(pred_idx)
true_char = idx_to_char(true_label)

plt.figure(figsize=(3,3))
plt.imshow(img.squeeze(), cmap='gray')
plt.title(f"True: {true_char}  Pred: {pred_char}  (prob {pred[0][pred_idx]:.2f})")
plt.axis('off')
plt.show()

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import random

# make sure you have at least one forward pass
_ = model.predict(test_images[:1])

# pick a random image
vis_i = random.randint(0, len(test_images)-1)
img = test_images[vis_i]
input_img = np.expand_dims(img, axis=0)

# identify the last conv layer safely
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        last_conv_layer = layer
        break

# get model output and gradients directly
grad_model = tf.keras.models.Model(
    inputs=model.layers[0].input,
    outputs=[last_conv_layer.output, model.layers[-1].output]
)

# compute Grad-CAM
with tf.GradientTape() as tape:
    conv_outputs, predictions = grad_model(input_img)
    pred_index = tf.argmax(predictions[0])
    loss = predictions[:, pred_index]

grads = tape.gradient(loss, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
conv_outputs = conv_outputs[0]
heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)
heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

# prediction label
pred_label = np.argmax(predictions[0])

# plot
plt.figure(figsize=(6,3))
plt.subplot(1,2,1)
plt.imshow(img.squeeze(), cmap='gray')
plt.title("Original")
plt.axis('off')

plt.subplot(1,2,2)
plt.imshow(img.squeeze(), cmap='gray')
plt.imshow(heatmap, cmap='jet', alpha=0.5)
plt.title(f"Grad-CAM | Pred: {idx_to_char(pred_label)}")
plt.axis('off')
plt.show()
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 🔹 Display Confusion Matrix
plt.figure(figsize=(10,8))
sns.heatmap(cm, cmap='Blues', annot=False)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# 🔹 Display Grad-CAM again
plt.figure(figsize=(3,3))
plt.imshow(img.squeeze(), cmap='gray')
plt.imshow(heatmap, cmap='jet', alpha=0.5)
plt.title(f"Grad-CAM | Pred: {idx_to_char(pred_label)}")
plt.axis('off')
plt.show()

# 🔹 Show prediction result in text form
print("✅ Model Prediction Summary")
print(f"Predicted Letter  : {idx_to_char(pred_label)}")
print(f"Prediction Confidence: {np.max(model.predict(input_img))*100:.2f}%")
