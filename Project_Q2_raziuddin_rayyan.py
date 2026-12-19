# Rayyan Raziuddin
# TAC 259
# Final Project
# Question 2

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb
from pandas.core.common import random_state
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score
from tensorflow import keras

keras.utils.set_random_seed(2026)

#read data
dood_df = pd.read_csv("doodles.csv").copy()
print(dood_df.head())

#count of each word
plt.figure(figsize=(10,5))
sb.countplot(x="label", data=dood_df)
plt.xticks(rotation=45)
plt.title("Number of doodles per word")
plt.tight_layout()
plt.show()

# words into numbers and vice cersa
words = sorted(dood_df['label'].unique())
word_num = {word:i for i, word in enumerate(words)}
num_word = {i:word for word, i in word_num.items()}
dood_df["label_num"] = dood_df["label"].map(word_num)
print(word_num)

#features and target
pixcol = ["pixel" + str(i) for i in range(784)]
X = dood_df[pixcol]
y = dood_df["label_num"]

#25 random doodles in 5x5 grid
sample = dood_df.sample(25, random_state=2026)
plt.figure(figsize=(8,8))
for i in range(25):
    plt.subplot(5,5, i+1)
    row = sample[pixcol].iloc[i].values
    plt.imshow(row.reshape(28,28), cmap="gray_r")
    plt.title(sample["label"].iloc[i])
    plt.axis("off")
plt.tight_layout()
plt.show()

#scale pixel
X = X / 255

#70/30 split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2026, stratify=y)
print("X_train:", X_train.shape, " y_train:", y_train.shape)
print("X_test:", X_test.shape, " y_test:", y_test.shape)

#CNN model
X_train = X_train.values.reshape(-1, 28, 28, 1)
X_test = X_test.values.reshape(-1, 28, 28, 1)

model = keras.models.Sequential()
model.add(keras.layers.Input(shape=(28,28,1)))
model.add(keras.layers.Conv2D(32, (3,3), activation="relu", padding="same"))
model.add(keras.layers.MaxPooling2D((2,2)))
model.add(keras.layers.Conv2D(64,(3,3), activation="relu", padding="same"))
model.add(keras.layers.MaxPooling2D((2,2)))
model.add(keras.layers.Flatten())
model.add(keras.layers.Dense(128, activation="relu"))
model.add(keras.layers.Dropout(0.3))
model.add(keras.layers.Dense(15, activation="softmax"))

#model summary
model.summary()

#compile
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

#20 epochs train
history = model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))

#loss and accruacy curve
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Test loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.subplot(1,2,2)
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Test accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.show()

#confusion matrix with words as label
y_pred = np.argmax(model.predict(X_test), axis=1)
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(10,10))
ConfusionMatrixDisplay(cm, display_labels=words).plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
plt.title("Confusion matrix")
plt.tight_layout()
plt.show()

# first 16 test dodoles, predicted vs actual
y_test_arr = y_test.values
plt.figure(figsize=(9,9))
for i in range(16):
    plt.subplot(4,4,i+1)
    plt.imshow(X_test[i].reshape(28,28), cmap="gray_r")
    plt.title("Pred: " + num_word[y_pred[i]] + "\nActual: " + num_word[y_test_arr[i]], fontsize=9)
    plt.axis("off")
plt.tight_layout()
plt.show()

#one random miscalssified dodole
worng = np.where(y_pred != y_test_arr)[0]
print("Wrong predictions:", len(worng), "of", len(y_test_arr))
if len(worng) > 0:
    i = np.random.choice(worng)
    plt.imshow(X_test[i].reshape(28,28), cmap="gray_r")
    plt.title("Predicted: " + num_word[y_pred[i]] + " Actual: " + num_word[y_test_arr[i]])
    plt.axis("off")
    plt.show()

# pair of words moedel meixs up most
cm_off = cm.copy()
np.fill_diagonal(cm_off,0)
count_pair = cm_off + cm_off.T
a, b = np.unravel_index(np.argmax(count_pair), count_pair.shape)
print("Most confused pair:", words[a], "and", words[b], "-", count_pair[a,b], "mistakes")

