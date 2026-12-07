# AI Support Assistant for Small Businesses

A support-triage tool that reads a customer message, finds the answer in the business's **own documents**,
drafts a reply, and **escalates to a human** when it is not sure. The demo uses a fictional clinic
("Sunrise Family Clinic"), but any business FAQ can be uploaded.

> Built for the Napster Corp. AI Solutions Architect Intern project submission.

## The problem

Small businesses (clinics, coaching centres, shops) answer the same questions all day: timings, fees,
bookings, reports. Generic chatbots are risky because they can invent answers, which is especially
dangerous for medical topics. This tool only answers from the business's documents and hands uncertain,
urgent or clinical questions to a person.

## How it works

```
Customer message
      |
      v
 1. Retrieve  - TF-IDF over character n-grams finds the 5 most relevant FAQ sections
      |
      v
 2. Generate  - Gemini (free tier) or Claude classifies the message and drafts a reply
      |         using ONLY the retrieved sections, returned as structured JSON
      v
 3. Guardrail (plain Python, not left to the model) escalates to a human if:
      - the answer is not in the documents
      - confidence is below 60%
      - urgency is high (e.g. chest pain)
      - the question needs clinical judgement (e.g. "can I stop my medicine?")
      |
      v
 Safe to send   or   Human review
```

## Features

* Category, urgency and confidence for every message
* Reply grounded in a named source section, with the retrieved sections shown for transparency
* Code-level guardrail for missing answers, low confidence, emergencies and medical advice
* Works with Gemini (free tier) or Claude by setting one environment variable
* Automatic retry and model fallback when the API is overloaded
* Upload your own FAQ (markdown or text, sections start with `## `)
* `evaluate.py` runs 10 labelled test messages and reports accuracy

## Run it locally

```bash
python -m venv venv
venv\\Scripts\\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt

# Choose ONE provider
set GEMINI\_API\_KEY=your-key        # free: aistudio.google.com/apikey   (Mac/Linux: export ...)
set ANTHROPIC\_API\_KEY=your-key     # Claude, paid credit required

streamlit run app.py               # launch the app
python evaluate.py                 # run the 10-message evaluation
```

Never commit API keys. They are read from environment variables only.

## Evaluation results

|Metric|Result|
|-|-|
|Category accuracy|10 / 10|
|Escalation accuracy|9 / 10|

## What I learned while building it

* **Retrieval bug:** my first test failed because word-based search missed "Saturdays" vs "Saturday".
Switching to character n-grams fixed it. The lesson: inspect what the retriever returns before blaming the model.
* **Guardrails belong in code:** a safe-sounding reply to "can I stop my blood pressure medicine?" was still
marked safe to send, so I added an explicit clinical-judgement rule that forces human review.
* **Provider flexibility:** the app runs on Gemini's free tier and can switch to Claude, which keeps costs
at zero for a small business.

## AI tools used

* **Claude** for architecture design, writing and debugging the code, and prompt design
* **Gemini API** as the model inside the app (free tier)
* **Streamlit** for the interface, **scikit-learn** for retrieval

## Limitations and next steps

* TF-IDF retrieval is simple; embeddings would handle paraphrases better
* Test set is small (10 messages) and written by me
* Next: a review dashboard for escalated cases, a case log, multilingual replies (Malayalam/Hindi),
and WhatsApp integration

## Files

|File|Purpose|
|-|-|
|`app.py`|Streamlit interface|
|`core.py`|Retrieval, model call, guardrail|
|`evaluate.py`|Runs the labelled test messages|
|`faq.md`|Sample knowledge base (fictional clinic)|
|`test\_messages.json`|10 labelled test messages|



