🤖 ## RAG AI Interviewer (PrepRAG)

Ask machine learning and deep learning interview questions and get answers generated from source PDFs, using Retrieval-Augmented Generation (RAG).

**Live demo:** https://preprag-d6emgzjxecb87edoaf5dif.streamlit.app

## Features
- Answers are restricted to the retrieved PDF content
- Out-of-scope questions are rejected without calling the LLM
- Answers stream as they are generated
- Shows the source file, page and text snippet used
- Debug panel with timings and retrieval distances

## Tech Stack
Python, Streamlit, ChromaDB, Sentence Transformers, Groq API

## How It Works
1. The PDFs are split into chunks (size 800, overlap 120) and stored in ChromaDB.
2. The question is embedded with `all-MiniLM-L6-v2`.
3. ChromaDB returns the 5 closest chunks.
4. If the best distance is above 1.1, the app reports that the information was not found.
5. Otherwise, the chunks and question are sent to `openai/gpt-oss-120b` on Groq (temperature 0, up to 1500 tokens).

## Run Locally
```bash
git clone https://github.com/vedikadwivedi3601-tech/PrepRAG.git
cd PrepRAG
pip install -r requirements.txt
```

Create `.streamlit/secrets.toml` and keep it out of Git:
```toml
GROQ_API_KEY = "your_api_key"
```

Start the app:
```bash
streamlit run app.py
```

The app expects a `chroma_db/` folder containing a collection named `ml_knowledge`.

## Settings
These are set at the top of `app.py`.

| Setting | Value | Purpose |
|---|---|---|
| `TOP_K` | 5 | Chunks retrieved per question |
| `MAX_DISTANCE` | 1.1 | Out-of-scope threshold |
| `SNIPPET_CHARS` | 600 | Source preview length |
| `MAX_NEW_TOKENS` | 1500 | Maximum answer length |
| `MODEL` | `openai/gpt-oss-120b` | LLM used on Groq |

## Future Improvements
- Add follow-up questions with chat history
- Evaluate retrieval quality on a set of test questions
- Let users upload their own PDFs

## Author
**Vedika Dwivedi**: [GitHub](https://github.com/vedikadwivedi3601-tech) · [LinkedIn](https://linkedin.com/in/vedika-dwivedi-b84746279)
