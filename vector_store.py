import numpy as np

class MockVectorStore:
    def __init__(self):
        self.embeddings = []
        self.texts = []

    def add_texts(self, texts):
        for t in texts:
            # Generate a mock 128-dimension vector
            vector = np.random.rand(128)
            self.embeddings.append(vector)
            self.texts.append(t)

    def similarity_search(self, query, k=2):
        query_vector = np.random.rand(128)
        scores = []
        for emb in self.embeddings:
            score = np.dot(emb, query_vector) / (np.linalg.norm(emb) * np.linalg.norm(query_vector))
            scores.append(score)
        
        idx = np.argsort(scores)[::-1][:k]
        return [self.texts[i] for i in idx]
