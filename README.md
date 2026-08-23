# AI Customer Support Employee

An AI-powered customer support system that answers customer questions using a knowledge base and Google Gemini.

## Problem Statement

- Customer support teams receive many repetitive questions.
- Manual responses take time.
- Keyword-based systems may fail when customers use different wording.
- This project automates common support queries.
- Low-confidence questions are escalated to human support.

## Key Features

- Classifies customer queries into:
  - Billing
  - Technical
  - Account Access
- Uses RAG to retrieve relevant knowledge.
- Uses FAISS for similarity search.
- Uses Google Gemini to generate answers.
- Checks retrieval confidence before answering.
- Escalates low-confidence questions.
- Creates a support ticket for escalated queries.
- Displays the source used for the answer.
- Provides a simple web chat interface.

## System Workflow

```text
Customer Question
       ↓
Intent Classification
       ↓
RAG Retrieval
       ↓
FAISS Similarity Search
       ↓
Confidence Check
        |
    -------
    |      |
   High   Low
    ↓      ↓
 Gemini   Human
    ↓    Escalation
 AI Answer   ↓
          Support Ticket
```
## Tech Stack

- Python – Backend and AI logic
- Flask – Web application
- Sentence Transformers – Text embeddings
- FAISS – Vector similarity search
- Google Gemini – AI response generation
- HTML/CSS/JavaScript – Frontend
- Markdown – Knowledge base

## Project Structure
```text
customer_support_ai_employee/
│
├── app.py
├── ai_employee.py
├── llm_service.py
├── requirements.txt
├── README.md
│
├── rag/
│   ├── classifier.py
│   └── retriever.py
│
├── knowledge_base/
│   ├── billing.md
│   ├── technical.md
│   └── account_access.md
│
├── templates/
│   └── index.html
│
└── data/
```

## Running the Project

- Create a virtual environment.
- Install the dependencies listed in `requirements.txt`.

Then run:

```bash
python app.py
```
Open the local Flask URL shown in the terminal

## Safety

- Answers are generated using retrieved knowledge.
- The system checks retrieval confidence before answering.
- Low-confidence queries are escalated to humans.
- This reduces unsupported or hallucinated responses.
- API keys are stored securely in environment variables.

## Future Improvements

- Human support-agent dashboard
- Ticket status tracking
- Persistent ticket database
- Conversation history
- Analytics dashboard


