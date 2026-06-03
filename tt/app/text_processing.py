import re
from typing import List

from nltk.stem.porter import PorterStemmer


porter = PorterStemmer()


def preprocessor(text: str) -> str:
    """Match the notebook cleaning: strip HTML/punctuation and lowercase."""
    text = re.sub("<[^>]*>", "", text or "")
    text = re.sub(r"[^\w\s]", "", text)
    return text.lower()


def tokenizer_porter(text: str) -> List[str]:
    return [porter.stem(word) for word in text.split()]
