# AI Teaching Assistant using Retrieval-Augmented Generation (RAG)

## Overview

This project implements an AI-powered Teaching Assistant for a Web Development course using **Retrieval-Augmented Generation (RAG)**.

Instead of relying solely on the knowledge of a Large Language Model (LLM), the assistant retrieves the most relevant lecture transcript chunks from the course material and generates context-aware responses grounded in the retrieved content.

The assistant can guide students by identifying the lecture, timestamp, and explanation corresponding to their query, making navigation through long lecture videos significantly easier.

---

## Features

- Transcribe lecture videos using Whisper
- Translate Hindi lectures into English
- Create timestamp-aware transcript chunks with metadata
- Generate semantic embeddings using **BGE-M3**
- Store embeddings efficiently using **Joblib**
- Perform semantic retrieval using **Cosine Similarity**
- Generate answers using **Qwen3** through Ollama
- Return lecture number, lecture title, and timestamps for navigation
- Restrict responses to course-related questions

---

## System Architecture

```text
Course Videos
      │
      ▼
Whisper Transcription
      │
      ▼
English Translation
      │
      ▼
Transcript Chunking
      │
      ▼
Metadata Generation
      │
      ▼
BGE-M3 Embeddings
      │
      ▼
embeddings.pkl
      │
      ▼
User Question
      │
      ▼
Query Embedding
      │
      ▼
Cosine Similarity Search
      │
      ▼
Top-K Relevant Chunks
      │
      ▼
Qwen3 (Ollama)
      │
      ▼
Final Answer
```

---

## Project Structure

```text
AI_Teaching_Assistant/

├── audios/
├── jsons/
├── create_embeddings.py
├── speechtotext.py
├── retrieve.py
├── embeddings.pkl
├── requirements.txt
└── README.md
```

---

## Technology Stack

| Category             | Technology                       |
| -------------------- | -------------------------------- |
| Programming Language | Python                           |
| Speech Recognition   | Whisper                          |
| Translation          | Whisper                          |
| Embedding Model      | BGE-M3                           |
| LLM                  | Qwen3                            |
| LLM Runtime          | Ollama                           |
| Data Processing      | Pandas, NumPy                    |
| Similarity Search    | Scikit-Learn (Cosine Similarity) |
| Embedding Storage    | Joblib                           |

---

## RAG Pipeline

### 1. Video Processing

Lecture videos are downloaded and converted into text using Whisper. Hindi lectures are translated into English during transcription.

### 2. Transcript Chunking

The transcript is divided into meaningful chunks.

Each chunk stores:

- Lecture Number
- Lecture Title
- Start Timestamp
- End Timestamp
- Transcript Text

### 3. Embedding Generation

Each transcript chunk is converted into a semantic vector representation using the **BGE-M3** embedding model.

The generated embeddings are stored locally for efficient retrieval.

### 4. Semantic Retrieval

When a user submits a query:

- Generate an embedding for the user's question
- Compare the query embedding against all stored chunk embeddings
- Compute cosine similarity
- Retrieve the Top-K most relevant chunks

### 5. Answer Generation

The retrieved chunks are provided as context to **Qwen3**, which generates an answer grounded entirely in the retrieved lecture content.

The response includes:

- Answer to the query
- Lecture Number
- Lecture Title
- Timestamp(s)
- Navigation guidance

---

## Installation

Clone the repository

```bash
git clone https://github.com/your-username/AI-Teaching-Assistant.git
```

Move into the project directory

```bash
cd AI-Teaching-Assistant
```

Install dependencies

```bash
pip install -r requirements.txt
```

Install Ollama from:

```
https://ollama.com
```

Download the required models

```bash
ollama pull bge-m3
ollama pull qwen3:4b
```

---

## Usage

Generate embeddings

```bash
python create_embeddings.py
```

Run the assistant

```bash
python retrieve.py
```

Example questions

```text
What is HTML?

Explain the CSS Box Model.

Where is Flexbox introduced?

What are semantic HTML tags?
```

---

## Current Capabilities

- Video-based RAG
- Timestamp-aware retrieval
- Semantic search
- Local inference using Ollama
- Context-aware answer generation

---

## Roadmap

### Retrieval Improvements

- [ ] FAISS Vector Database
- [ ] Hybrid Search (BM25 + Semantic Search)
- [ ] Cross-Encoder Re-ranking
- [ ] Dynamic Top-K Retrieval

### Knowledge Base Expansion

- [ ] PDF Support
- [ ] PowerPoint Support
- [ ] Assignment Retrieval
- [ ] Notes Retrieval
- [ ] Multi-course Knowledge Base

### AI Features

- [ ] Conversation Memory
- [ ] Quiz Generation
- [ ] Flashcard Generation
- [ ] Personalized Learning Recommendations
- [ ] Learning Progress Tracking

### Deployment

- [ ] FastAPI Backend
- [ ] React Frontend
- [ ] Docker Deployment
- [ ] REST API
- [ ] User Authentication

---

## Future Vision

The long-term objective of this project is to build a comprehensive AI-powered learning platform capable of:

- Understanding multiple courses simultaneously
- Providing personalized tutoring
- Generating quizzes and flashcards
- Tracking student learning progress
- Supporting lecture videos, PDFs, presentations, assignments, and notes
- Delivering accurate, citation-backed educational assistance

---

## Contributing

Contributions, suggestions, and improvements are welcome.

Feel free to fork the repository and submit a pull request.

---

## License

This project is released under the MIT License.
