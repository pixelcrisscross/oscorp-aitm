import os
import streamlit as st
from groq import Groq

LANGUAGES = ["English", "Hindi", "Kannada", "Marathi"]

class LLMAssistant:
    def __init__(self):
        self.client = None
        self.is_online = False
        
        api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY"))
        if api_key:
            try:
                self.client = Groq(api_key=api_key)
                self.is_online = True
            except Exception as e:
                print(f"Groq connection error: {e}")

    def generate_sentences(self, words: list, language: str) -> list:
        if not words:
            return []
            
        prompt = f"Convert these disjointed words into a natural, grammatically correct sentence in {language}. Provide ONLY the translated sentence, without quotes or conversational filler. Words: {', '.join(words)}"
        
        if not self.is_online:
            return [" ".join(words)]

        try:
            response = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama3-8b-8192",
            )
            return [response.choices[0].message.content.strip()]
        except Exception as e:
            print(f"Groq generation error: {e}")
            return [" ".join(words)]