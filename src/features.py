import re
from typing import Union

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from scipy import sparse
from scipy.sparse import lil_matrix

from src.preprocessing import clean_text

_TOKEN_RE = re.compile(r"<[A-Z_]+>|[a-z]+|[!?]")

class BagOfWords:
    def __init__(self, min_freq:int =1):
        self.min_freq = min_freq
        self.word_dict = None
        try:
            self.stop_word = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords')
            self.stop_word = set(stopwords.words('english'))

    def tokenize(self, text) -> list[str]:
        tokens = _TOKEN_RE.findall(clean_text(text))
        return [token for token in tokens
                if token not in self.stop_word]

    def fit(self, texts: Union[list[str], pd.Series]):
        all_tokens = [token for text in texts for token in self.tokenize(text)]
        words, counts = np.unique(all_tokens, return_counts=True)
        mask = counts >= self.min_freq
        self.word_dict = {word: idx for idx, word in enumerate(words[mask])}
        return self

    def transform(self, texts: Union[str, list[str], pd.Series]) -> sparse.csr_array:
        if isinstance(texts, str):
            items = [texts]
        elif isinstance(texts, pd.Series):
            items = texts.tolist()
        else:
            items = list(texts)

        matrix_shape = (len(items), len(self.word_dict))
        transform_matrix = lil_matrix(matrix_shape, dtype=np.uint32)
        for i, text in enumerate(items):
            if pd.isna(text):
                continue
            for word in self.tokenize(text):
                if word in self.word_dict:
                    transform_matrix[i, self.word_dict[word]] += 1

        return transform_matrix.tocsr()

    def fit_transform(self, texts):
        return self.fit(texts).transform(texts)


