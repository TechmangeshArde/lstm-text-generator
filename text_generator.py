import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping
import string

# 1. Load dataset
with open("shakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

# 2. Preprocess text
text = text.lower()  # lowercase
text = text.translate(str.maketrans("", "", string.punctuation))  # punctuation remove
words = text.split()  # split into words
print(f"Total words in corpus: {len(words)}")

# 3. Tokenize
tokenizer = Tokenizer()
tokenizer.fit_on_texts(words)
total_words = len(tokenizer.word_index) + 1
print(f"Unique words: {total_words}")

# 4. Create input sequences
sequence_length = 5
input_sequences = []

for i in range(sequence_length, min(len(words), 8000)):
    seq = words[i-sequence_length:i+1]
    encoded = tokenizer.texts_to_sequences([seq])[0]
    input_sequences.append(encoded)

input_sequences = np.array(input_sequences)
X = input_sequences[:,:-1]
y = input_sequences[:,-1]
print(X.shape, y.shape)

# 5. Build LSTM model
model = Sequential()
model.add(Embedding(total_words, 100))
model.add(LSTM(150, return_sequences=True))
model.add(LSTM(100))
model.add(Dense(total_words, activation='softmax'))

model.compile(loss='sparse_categorical_crossentropy', optimizer='adam')
model.summary()

# 6. Train model
early_stop = EarlyStopping(monitor='loss', patience=5)
model.fit(X, y, epochs=20, batch_size=64, verbose=1)

# 7. Text generation function
def generate_text(seed_text, next_words=50):
    for _ in range(next_words):
        token_list = tokenizer.texts_to_sequences([seed_text])[0]
        token_list = pad_sequences([token_list], maxlen=sequence_length, padding='pre')
        predicted = model.predict(token_list, verbose=0)
        predicted = np.log(predicted + 1e-8) / 0.8
        exp_preds = np.exp(predicted)
        predicted = exp_preds / np.sum(exp_preds)
        predicted_index = np.random.choice(len(predicted[0]), p=predicted[0])
        output_word = ""
        for word, index in tokenizer.word_index.items():
            if index == predicted_index:
                output_word = word
                break
        seed_text += " " + output_word
    return seed_text

# 8. Sample generated text
seed_texts = [
    "to be or not to",
    "the king said unto his",
    "shall i compare thee to"
]

for seed in seed_texts:
    print("\nSeed:", seed)
    print(generate_text(seed, next_words=50))
    print("-"*100)