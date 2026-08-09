# spam_detector_ai/loading_and_processing/preprocessor.py

import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


class Preprocessor:
    def __init__(self):
        # Initialize lemmatizer
        self.lemmatiser = WordNetLemmatizer()

        # Load stopwords
        self.stopwords_set = set(stopwords.words('english'))

        # Pattern to remove special characters
        self.special_char_pattern = re.compile('[^a-zA-Z]')

    def preprocess_text(self, text):
        """
        Preprocess text by:
        1. Removing special characters
        2. Converting to lowercase
        3. Tokenizing
        4. Removing stopwords (with small safeguard)
        5. Lemmatizing words
        """

        # Remove special characters
        text = self.special_char_pattern.sub(' ', str(text))

        # Convert to lowercase
        text = text.lower()

        # Tokenize
        tokens = text.split()

        # Remove stopwords but keep words longer than 2 characters
        tokens = [
            self.lemmatiser.lemmatize(word)
            for word in tokens
            if word not in self.stopwords_set or len(word) > 2
        ]

        # Prevent empty text (important fix)
        if len(tokens) == 0:
            tokens = ["empty"]

        # Join tokens back to string
        processed_text = ' '.join(tokens)

        return processed_text

    def preprocess(self, data):
        """
        Apply preprocessing to the 'text' column in the DataFrame
        """

        if 'text' not in data.columns:
            raise ValueError("DataFrame must contain a 'text' column")

        data['processed_text'] = data['text'].apply(self.preprocess_text)

        return data