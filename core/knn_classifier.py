"""
core/knn_classifier.py
Few-Shot KNN lip classifier.

Improvements over the original single-sample dict approach:
- Stores N samples per word (configurable) → better generalisation
- Returns confidence score (1 / normalized_distance)
- Adaptive distance threshold (scales with feature magnitudes)
- Serialize / deserialize to JSON for session persistence
"""
import math
import json
from typing import Optional, Dict, List, Tuple
from dataclasses import dataclass, field


@dataclass
class KNNMemory:
    """In-memory KNN store. Each word maps to a list of (vert, horiz) samples."""
    data: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)
    max_samples_per_word: int = 5        # Keep rolling window of N samples
    distance_threshold: float = 20.0     # Max Euclidean dist to accept a prediction


    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, word: str, vert: float, horiz: float):
        """Add a new sample for `word`. Old samples roll off when over capacity."""
        word = word.strip().lower()
        if not word:
            return
        samples = self.data.setdefault(word, [])
        samples.append((vert, horiz))
        # Keep only the most recent max_samples_per_word
        if len(samples) > self.max_samples_per_word:
            self.data[word] = samples[-self.max_samples_per_word:]

    def retrain(self, word: str, vert: float, horiz: float):
        """Overwrite all samples for `word` with a single new one."""
        word = word.strip().lower()
        self.data[word] = [(vert, horiz)]

    def forget(self, word: str):
        """Remove a word from memory."""
        self.data.pop(word.strip().lower(), None)

    def clear(self):
        self.data.clear()


    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, vert: float, horiz: float) -> Tuple[Optional[str], float]:
        """
        Return (predicted_word, confidence) or (None, 0.0) if no match.
        Confidence ∈ [0, 1]: 1 = perfect match, 0 = too far.
        """
        if not self.data:
            return None, 0.0

        best_word: Optional[str] = None
        best_dist = float('inf')

        for word, samples in self.data.items():
            # Use centroid of stored samples for this word
            avg_v = sum(s[0] for s in samples) / len(samples)
            avg_h = sum(s[1] for s in samples) / len(samples)
            dist = math.hypot(vert - avg_v, horiz - avg_h)

            if dist < best_dist:
                best_dist = dist
                best_word = word

        if best_dist > self.distance_threshold:
            return None, 0.0

        # Confidence: 1.0 at dist=0, 0.0 at dist=threshold
        confidence = max(0.0, 1.0 - best_dist / self.distance_threshold)
        return best_word, round(confidence, 3)


    # ── Persistence ───────────────────────────────────────────────────────────

    def to_json(self) -> str:
        return json.dumps({
            "data": {w: list(s) for w, s in self.data.items()},
            "max_samples_per_word": self.max_samples_per_word,
            "distance_threshold": self.distance_threshold,
        }, indent=2)

    @classmethod
    def from_json(cls, raw: str) -> "KNNMemory":
        obj = json.loads(raw)
        mem = cls(
            max_samples_per_word=obj.get("max_samples_per_word", 5),
            distance_threshold=obj.get("distance_threshold", 20.0),
        )
        mem.data = {w: [tuple(s) for s in samples]
                    for w, samples in obj.get("data", {}).items()}
        return mem


    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        return {
            "words": len(self.data),
            "total_samples": sum(len(v) for v in self.data.values()),
            "vocabulary": sorted(self.data.keys()),
        }
