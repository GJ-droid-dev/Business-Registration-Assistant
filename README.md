# BharatBiz AI - India Business Registration Assistant

An AI-powered assistant designed to navigate the complexities of Indian business compliance. It acts as an expert on procedures related to the Ministry of Corporate Affairs (MCA), Department for Promotion of Industry and Internal Trade (DPIIT), and MSME registrations.

It uses a Retrieval-Augmented Generation (RAG) pipeline to fetch verified facts from government portals, ensuring accuracy and avoiding hallucinated legal advice.

## Features
- **Strict Factual Compliance**: A purpose-built AI that only answers using official documentation.
- **Output & Input Guards**: Blocks processing of Sensitive PII (PAN, Aadhaar, CIN, Bank Accounts) and ensures the assistant refuses to provide strategic, financial, or legal advice.
- **Daily Auto-Sync**: An automated scraper that keeps the vector database up to date with the latest guidelines.
- **FastAPI Backend**: Asynchronous endpoints, rate-limited and optimized for production traffic.
- **Responsive UI**: A beautiful, vanilla CSS single-page application integrating directly with the API.

## Tech Stack
- **Backend**: FastAPI, Python 3.12, Uvicorn
- **AI Models**: Groq (`llama3-70b-8192`), BAAI/bge-large-en-v1.5 (embeddings)
- **Vector DB**: Pinecone Serverless
- **Metadata DB**: Neon (Serverless Postgres)
- **Deployment**: Fly.io (Docker)

## Local Setup

### 1. Requirements
- Python 3.12+
- Node (Optional, for tooling)

### 2. Install Dependencies
```bash
git clone https://github.com/GJ-droid-dev/Business-Registration-Assistant.git
cd Business-Registration-Assistant
python -m venv .venv
source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`
pip install -e .
```

### 3. Environment Variables
Create a `.env` file in the root directory and add the following keys:
```ini
GROQ_API_KEY=your_groq_key
PINECONE_API_KEY=your_pinecone_key
PINECONE_INDEX_NAME=biz-reg-india
NEON_DATABASE_URL=postgresql://user:pass@host/db?sslmode=require
```

### 4. Run the Server
```bash
python -m uvicorn app.main:app --reload
```
Visit `http://127.0.0.1:8000` to use the application.

## Deployment
This application is configured for deployment on Fly.io.
1. `fly auth login`
2. `fly launch`
3. `fly secrets set GROQ_API_KEY="..." ...`
4. `fly deploy`

## License
MIT License
