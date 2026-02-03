import streamlit as st
import numpy as np
import pickle
import tensorflow
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model and tokenizer
model = load_model('next_word_lstm.h5')
with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

def predict_next_word(model, tokenizer, text, max_sequence_length):
    # Convert text to sequence
    token_list = tokenizer.texts_to_sequences([text])[0]

    if len(token_list) == 0:
        return ""

    # 🔐 CRITICAL FIX: limit tokens to embedding vocab size
    embedding_vocab_size = model.layers[0].input_dim
    token_list = [token for token in token_list if token < embedding_vocab_size]

    if len(token_list) == 0:
        return ""

    # Ensure correct padding length
    max_len = model.input_shape[1]
    token_list = pad_sequences([token_list], maxlen=max_len, padding='pre')

    # Predict
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = predicted.argmax(axis=-1)[0]

    # Map index back to word safely
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word

    return ""


# Streamlit app
st.title("Next Word Prediction using LSTM")
input_text = st.text_input("Enter the sequence of words", "You are Sunshine")
if st.button("Predict The following word"):  # Fixed syntax error here
    max_sequence_length = model.input_shape[1]  # Ensure correct sequence length
    predicted_word = predict_next_word(model, tokenizer, input_text, max_sequence_length)
    st.write(f'Next word: {predicted_word}')
