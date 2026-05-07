import json
import numpy as np
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field

@dataclass
class KNNMemory:
    # data maps word -> list of 11D feature vectors
    data: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    max_samples_per_word: int = 5
    # Threshold is much smaller now because our 11 features are normalized ratios [0, 1]
    distance_threshold: float = 0.8 

    def fetch_from_cloud(self, db):
        """Pull the global gesture memory from Firestore on startup."""
        if not db:
            return
        try:
            # Using a new collection name so old 2D data doesn't crash the 11D math
            docs = db.collection("knn_memory_11d").stream()
            self.data.clear()
            for doc in docs:
                word = doc.id
                samples = doc.to_dict().get("samples", [])
                
                parsed_samples = []
                for s in samples:
                    if isinstance(s, dict) and "features" in s:
                        parsed_samples.append(np.array(s["features"], dtype=np.float32))
                        
                if parsed_samples:
                    self.data[word] = parsed_samples
        except Exception as e:
            print(f"Error fetching from cloud: {e}")

    def train(self, word: str, features: np.ndarray, db=None):
        word = word.strip().lower()
        if not word or features is None:
            return
        
        samples = self.data.setdefault(word, [])
        samples.append(features)
        
        # Keep only the latest N samples
        if len(samples) > self.max_samples_per_word:
            self.data[word] = samples[-self.max_samples_per_word:]
            
        if db:
            # Convert numpy arrays to standard Python lists for Firestore
            cloud_format = [{"features": s.tolist()} for s in self.data[word]]
            db.collection("knn_memory_11d").document(word).set({
                "samples": cloud_format
            })

    def forget(self, word: str, db=None):
        word = word.strip().lower()
        self.data.pop(word, None)
        if db:
            db.collection("knn_memory_11d").document(word).delete()

    def clear(self, db=None):
        if db:
            for word in list(self.data.keys()):
                db.collection("knn_memory_11d").document(word).delete()
        self.data.clear()

    def predict_top_k(self, features: np.ndarray, k: int = 3) -> List[Tuple[str, float]]:
        """Returns the top K best matching words and their confidences."""
        if not self.data or features is None:
            return []

        results = []

        for word, samples in self.data.items():
            # Calculate the average position (centroid) of all training samples for this word
            centroid = np.mean(samples, axis=0)
            
            # Calculate Euclidean distance across all 11 dimensions
            dist = float(np.linalg.norm(features - centroid))

            if dist < self.distance_threshold:
                # Map distance to a 0.0 - 1.0 confidence score
                conf = max(0.0, 1.0 - (dist / self.distance_threshold))
                results.append((word, conf, dist))

        # Sort by distance (lowest distance = best match)
        results.sort(key=lambda x: x[2])
        
        # Return just the (word, confidence)
        return [(w, round(c, 3)) for w, c, _ in results[:k] if c > 0]

    def predict(self, features: np.ndarray) -> Tuple[Optional[str], float]:
        """Backwards compatibility for single predictions."""
        top_k = self.predict_top_k(features, k=1)
        if top_k:
            return top_k[0][0], top_k[0][1]
        return None, 0.0

    def to_json(self) -> str:
        return json.dumps({
            "data": {w: [s.tolist() for s in samples] for w, samples in self.data.items()},
            "max_samples_per_word": self.max_samples_per_word,
            "distance_threshold": self.distance_threshold,
        }, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "KNNMemory":
        obj = json.loads(raw)
        mem = cls(
            max_samples_per_word=obj.get("max_samples_per_word", 5),
            distance_threshold=obj.get("distance_threshold", 0.8),
        )
        mem.data = {w: [np.array(s, dtype=np.float32) for s in samples]
                    for w, samples in obj.get("data", {}).items()}
        return mem

    def stats(self) -> dict:
        return {
            "words": len(self.data),
            "total_samples": sum(len(v) for v in self.data.values()),
            "vocabulary": sorted(self.data.keys()),
        }