Accepted question file formats for questions_io.load_questions():

1. JSONL (.jsonl): one JSON object per line
   Required: "question"
   Optional: "id", "type", "reference_answer"
   Example:
   {"id": "q1", "question": "Which drum is used in Koodiyattam?", "type": "factual", "reference_answer": "Mizhavu"}

2. CSV (.csv): header row with column "question"
   Optional columns: "id", "type", "reference_answer"

3. Plain text (.txt): one question per non-empty line

Note: If "id" is omitted or empty, a stable ID is derived from SHA-256(question) ("q_<10-hex>").
