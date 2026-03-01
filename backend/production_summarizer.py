from transformers import pipeline
import re

class ProductionSummarizer:
    def __init__(self):
        self.model = pipeline(
            "summarization",
            model="t5-small"
        )

    def generate(self, text):   # ← Now inside class
        text = "summarize: " + text

        result = self.model(
            text,
            max_length=200,
            min_length=80,
            do_sample=False,
            num_beams=4,
            length_penalty=1.2,
            early_stopping=True
        )

        summary = result[0]["summary_text"]

        # Capitalize first letter of each sentence
        summary = summary.strip()
        summary = re.sub(r'(^|\.\s+)([a-z])',
                         lambda x: x.group(1) + x.group(2).upper(),
                         summary)

        return summary