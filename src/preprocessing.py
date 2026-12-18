import re

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'(https?://\S+|www\.\S+)', ' <URL> ', text)
    text = re.sub(r'[\$£€]\s*\d+([.,]\d+)?', ' <MONEY> ', text)
    text = re.sub(r'\d+\s*%', ' <PERCENT> ', text)
    text = re.sub(r'\b\d+\b', ' <NUMBER> ', text)

    text = re.sub(r'!{2,}', ' <MULTI_EXCLAM> ', text)
    text = re.sub(r'\?{2,}', ' <MULTI_QUEST> ', text)
    text = re.sub(r'([!?])', r' \1 ', text)

    return re.sub(r"\s+", " ", text).strip()