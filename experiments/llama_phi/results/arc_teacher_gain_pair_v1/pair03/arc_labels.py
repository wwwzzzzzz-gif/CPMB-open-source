import re

def parse_prediction(text, allowed):
    for pattern in (r"\b([A-E])\b", r"\b([a-e])\b"):
        match = re.search(pattern, text.strip())
        if match:
            label = match.group(1).upper()
            return label if label in allowed else ""
    return ""
