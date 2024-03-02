import hashlib
import math
import re

_WORD_RE = re.compile(r"\w+", re.UNICODE)


class HashingEmbedder:
    def __init__(self, dimensions=512):
        if dimensions <= 0:
            raise ValueError("dimensions must be greater than 0.")
        self.dimensions = dimensions

    def embed(self, text):
        vector = [0.0] * self.dimensions
        if not text:
            return vector
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            return vector
        features = {}
        for token in tokens:
            key = f"w:{token}"
            features[key] = features.get(key, 0.0) + 1.0
            if len(token) >= 3:
                padded = f"^{token}$"
                for index in range(len(padded) - 2):
                    key = f"c:{padded[index:index + 3]}"
                    features[key] = features.get(key, 0.0) + 0.5
        for first, second in zip(tokens, tokens[1:]):
            key = f"b:{first} {second}"
            features[key] = features.get(key, 0.0) + 0.75
        for feature, count in features.items():
            weight = 1.0 + math.log(count)
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            bucket = value % self.dimensions
            sign = 1.0 if value & (1 << 63) else -1.0
            vector[bucket] += sign * weight
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return vector
        return [value / norm for value in vector]


def _cosine_similarity(left, right):
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match.")
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


class VectorStore:
    def __init__(self, embedder=None, dimensions=512):
        if embedder is None:
            self.embedder = HashingEmbedder(dimensions).embed
        elif callable(embedder):
            self.embedder = embedder
        elif hasattr(embedder, "embed"):
            self.embedder = embedder.embed
        else:
            raise TypeError("embedder must be callable or provide an embed method.")
        self.embeddings = []
        self.texts = []

    def __len__(self):
        return len(self.texts)

    def add_texts(self, texts):
        for text in texts:
            if not isinstance(text, str):
                raise TypeError("texts must contain strings.")
            if not text.strip():
                continue
            self.embeddings.append(list(self.embedder(text)))
            self.texts.append(text)

    def similarity_search_with_score(self, query, k=2):
        if k <= 0 or not self.embeddings:
            return []
        query_vector = list(self.embedder(query))
        if not any(query_vector):
            return []
        scores = [_cosine_similarity(query_vector, embedding) for embedding in self.embeddings]
        ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:k]
        return [(self.texts[index], scores[index]) for index in ranked]

    def similarity_search(self, query, k=2):
        return [text for text, _ in self.similarity_search_with_score(query, k)]
