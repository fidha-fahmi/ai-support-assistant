"""Core logic: retrieve relevant FAQ sections, ask Claude to classify + draft a reply,
then apply a code-level guardrail to decide whether a human must review."""
import json
import os
import time

import anthropic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_FALLBACKS = [GEMINI_MODEL, "gemini-3.7-flash", "gemini-3.6-flash"]
CONFIDENCE_THRESHOLD = 0.6
CATEGORIES = ["appointment", "billing", "medical_reports", "prescription",
              "general_info", "complaint", "emergency", "other"]

SYSTEM_PROMPT = f"""You are a customer support assistant for a small business.
You are given excerpts from the business's knowledge base and one customer message.

Rules:
1. Answer ONLY using the knowledge base excerpts. Never invent prices, timings, policies or medical advice.
2. If the excerpts do not contain the answer, set "answerable" to false and write a short, polite
   reply saying a team member will get back to them.
3. If the message describes a possible emergency, set urgency to "high" and tell them to call 108
   or go to the nearest hospital emergency department.
4. Keep replies warm, clear and under 100 words.
5. "confidence" is a number from 0 to 1: how sure you are the reply is fully supported by the excerpts.
6. If the customer asks whether to start, stop, change, skip or combine any medicine, or asks about
   symptoms, diagnosis or treatment, set "needs_clinical_judgement" to true. In the reply give only the
   clinic's policy (for example, book a consultation) and never any medical advice.
7. Category guide: "general_info" = hours, location, parking and services the knowledge base describes;
   "other" = anything the business does not cover or that is unrelated to the knowledge base.

Respond with ONLY a JSON object, no other text, with these keys:
"category": one of {CATEGORIES},
"urgency": "low" | "medium" | "high",
"answerable": true | false,
"confidence": number,
"source_section": title of the excerpt you used, or "none",
"reply": the drafted reply to the customer,
"needs_clinical_judgement": true | false,
"reasoning": one short sentence on why you chose this category and reply
"""


def load_chunks(text: str):
    """Split a markdown FAQ into sections at '## ' headings."""
    chunks, title, body = [], None, []
    for line in text.splitlines():
        if line.startswith("## "):
            if title:
                chunks.append({"title": title, "body": "\n".join(body).strip()})
            title, body = line[3:].strip(), []
        elif title:
            body.append(line)
    if title:
        chunks.append({"title": title, "body": "\n".join(body).strip()})
    return chunks


def retrieve(message: str, chunks, k: int = 5):
    """TF-IDF over character n-grams, so Saturday/Saturdays and close/closed still match.
    Simple and explainable; swap for embeddings later."""
    docs = [c["title"] + " " + c["body"] for c in chunks]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, lowercase=True)
    matrix = vectorizer.fit_transform(docs)
    sims = cosine_similarity(vectorizer.transform([message]), matrix)[0]
    top = sims.argsort()[::-1][:k]
    return [{**chunks[i], "score": float(sims[i])} for i in top]


def _parse_json(text: str):
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def provider_name() -> str:
    """Gemini (free tier) if GEMINI_API_KEY is set, otherwise Claude."""
    if os.getenv("GEMINI_API_KEY"):
        return f"Gemini ({GEMINI_MODEL})"
    return f"Claude ({MODEL})"


def _call_llm(prompt: str, client=None) -> str:
    if os.getenv("GEMINI_API_KEY"):
        from google import genai
        from google.genai import types
        gclient = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,
            max_output_tokens=2000,
        )
        last_error = None
        for model in dict.fromkeys(GEMINI_FALLBACKS):  # unique, in order
            for attempt in range(3):
                try:
                    resp = gclient.models.generate_content(
                        model=model, contents=prompt, config=config)
                    return resp.text or ""
                except Exception as e:  # retry on overload / rate limit, else try next model
                    last_error = e
                    msg = str(e)
                    busy = any(code in msg for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
                    if busy and attempt < 2:
                        time.sleep(2 * (attempt + 1))
                        continue
                    break
        raise last_error
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)
    client = client or anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    resp = client.messages.create(
        model=MODEL,
        max_tokens=700,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def analyze(message: str, chunks, client=None):
    top = retrieve(message, chunks)
    context = "\n\n".join(f"[{c['title']}]\n{c['body']}" for c in top)
    prompt = f"KNOWLEDGE BASE EXCERPTS:\n{context}\n\nCUSTOMER MESSAGE:\n{message}"
    text = _call_llm(prompt, client)

    try:
        result = _parse_json(text)
    except Exception:
        result = {"category": "other", "urgency": "medium", "answerable": False,
                  "confidence": 0.0, "source_section": "none",
                  "reply": "Thank you for reaching out. A team member will respond shortly.",
                  "reasoning": "Model output could not be parsed."}

    try:
        confidence = float(result.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    result["confidence"] = confidence

    # Guardrail enforced in code, not left to the model.
    result["escalate"] = (
        not result.get("answerable", False)
        or confidence < CONFIDENCE_THRESHOLD
        or result.get("urgency") == "high"
        or str(result.get("needs_clinical_judgement", False)).lower() == "true"
    )
    result["retrieved"] = top
    return result
