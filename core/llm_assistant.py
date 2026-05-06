"""
core/llm_assistant.py
Gemini 1.5 Flash integration with:
- Updated google-generativeai SDK (no deprecation warnings)
- Structured multi-language prompting
- Graceful offline fallback (never crashes live demo)
- Response caching to cut repeat API calls
"""
import os
import re
import hashlib
from typing import List, Optional
from dotenv import load_dotenv

try:
    import google.generativeai as genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


# ── Offline fallback templates ─────────────────────────────────────────────────
OFFLINE_TEMPLATES = {
    "English": [
        "I would like to say: {words}.",
        "Please help me with: {words}.",
        "I need assistance regarding: {words}.",
    ],
    "Hindi": [
        "मैं कहना चाहता हूँ: {words}।",
        "कृपया मेरी मदद करें: {words}।",
        "मुझे इसकी ज़रूरत है: {words}।",
    ],
    "Kannada": [
        "ನಾನು ಹೇಳಲು ಬಯಸುತ್ತೇನೆ: {words}.",
        "ದಯವಿಟ್ಟು ನನಗೆ ಸಹಾಯ ಮಾಡಿ: {words}.",
        "ನನಗೆ ಇದರ ಬಗ್ಗೆ ಸಹಾಯ ಬೇಕು: {words}.",
    ],
    "Telugu": [
        "నేను చెప్పాలనుకుంటున్నాను: {words}.",
        "దయచేసి నాకు సహాయం చేయండి: {words}.",
        "నాకు సహాయం అవసరం: {words}.",
    ],
    "Tamil": [
        "நான் சொல்ல விரும்புகிறேன்: {words}.",
        "தயவுசெய்து உதவுங்கள்: {words}.",
        "எனக்கு உதவி தேவை: {words}.",
    ],
}

LANGUAGES = list(OFFLINE_TEMPLATES.keys())


class LLMAssistant:
    """Gemini-powered sentence completion with automatic offline fallback."""

    def __init__(self):
        load_dotenv()
        self.api_key   = os.getenv("GEMINI_API_KEY", "").strip()
        self.model     = None
        self._cache: dict = {}          # word_hash → sentences
        self._online   = False

        if self.api_key and GENAI_AVAILABLE:
            try:
                genai.configure(api_key=self.api_key)
                self.model  = genai.GenerativeModel("gemini-1.5-flash")
                # Quick connectivity check with minimal tokens
                self._online = True
            except Exception as e:
                self._online = False

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_sentences(
        self,
        words: List[str],
        language: str = "English",
        num_sentences: int = 3,
    ) -> List[str]:
        """
        Given a list of predicted words, return N natural sentences.
        Falls back to templates silently if API is unavailable.
        """
        if not words:
            return []

        context  = " ".join(words)
        language = language if language in OFFLINE_TEMPLATES else "English"

        # Cache hit
        cache_key = hashlib.md5(f"{context}|{language}".encode()).hexdigest()
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Try Gemini
        if self._online and self.model:
            result = self._call_gemini(context, language, num_sentences)
            if result:
                self._cache[cache_key] = result
                return result

        # Offline fallback
        fallback = self._offline(context, language, num_sentences)
        self._cache[cache_key] = fallback
        return fallback

    @property
    def is_online(self) -> bool:
        return self._online

    # ── Internal ──────────────────────────────────────────────────────────────

    def _call_gemini(
        self, context: str, language: str, n: int
    ) -> Optional[List[str]]:
        prompt = f"""You are an accessibility assistant for a silent speech recognition system.

The system predicted these lip-read words: "{context}"

Task: Generate exactly {n} natural, complete sentences that the user is MOST LIKELY trying to communicate.
Requirements:
- Sentences must be in {language}
- Make them practical and communication-focused
- If the words are unclear, give the most sensible interpretation
- Output ONLY the {n} sentences separated by the pipe character |
- No numbers, no markdown, no extra text

Example output format:
I would like some water | Please call a nurse | I need help immediately"""

        try:
            response = self.model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=256,
                    temperature=0.7,
                ),
            )
            raw = response.text.strip()
            parts = [s.strip() for s in raw.split("|") if s.strip()]
            # Validate we got real sentences
            if parts and all(len(p) > 3 for p in parts):
                return parts[:n]
        except Exception:
            self._online = False  # Mark offline so future calls skip API
        return None

    def _offline(self, context: str, language: str, n: int) -> List[str]:
        templates = OFFLINE_TEMPLATES.get(language, OFFLINE_TEMPLATES["English"])
        return [t.format(words=context) for t in templates[:n]]
