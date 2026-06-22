import pandas as pd
from sklearn.model_selection import train_test_split
from keras.layers import TextVectorization
import matplotlib.pyplot as plt



def processed_data_for_model(df):
    """
    The text vectorization layer is used to convert the text data into a format that can be fed into the model. It tokenizes the text and converts it into a sequence of integers. The max_tokens parameter limits the number of unique tokens to 10,000, and output_sequence_length ensures that all sequences are of the same length (500 in this case). The adapt method is called to fit the vectorizer on the review data, allowing it to learn the vocabulary. Finally, the vectorizer is applied to the review data to get the vectorized representation (X) and the vectorizer itself is returned for later use (e.g., during inference).
    """
    vectorizer = TextVectorization(max_tokens=10000, output_sequence_length=500, pad_to_max_tokens=True)
    vectorizer.adapt(df['review'].values)
    X = vectorizer(df['review'].values)
    # added .values to convert the pandas Series to a numpy array so that the indices etc are removed
    y = df['sentiment'].map({'positive': 1, 'negative': 0}).values
    x_train, x_val, y_train, y_val = train_test_split(X.numpy(), y, test_size=0.2, random_state=42, stratify=y)
    return x_train, x_val, y_train, y_val, vectorizer


def plot_training_history(history):
    """
    This function takes the training history of a model and plots the training and validation loss and accuracy over epochs. It helps visualize how well the model is learning and whether it's overfitting or underfitting.
    """
    # Plotting loss
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Plotting accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy Over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

__all__ = ['processed_data_for_model', 'plot_training_history']