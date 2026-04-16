import re
from typing import List, Dict


class ClaimExtractor:
    def extract(self, text: str) -> List[str]:
        if not text:
            return []
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        claims = [s for s in sentences if len(s.split()) > 3]
        return claims

    def extract_with_positions(self, text: str) -> List[Dict]:
        if not text:
            return []

        sentences = []
        pos = 0

        for match in re.finditer(r'[.!?]+', text):
            start = pos
            end = match.end()
            sentence = text[start:end].strip()
            if sentence and len(sentence.split()) > 3:
                sentences.append({
                    "text": sentence,
                    "position": start,
                    "end": end
                })
            pos = end

        if pos < len(text):
            sentence = text[pos:].strip()
            if sentence and len(sentence.split()) > 3:
                sentences.append({
                    "text": sentence,
                    "position": pos,
                    "end": len(text)
                })

        return sentences
