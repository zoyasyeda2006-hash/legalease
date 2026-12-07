# LegalEase AI

LegalEase AI is an India-specific, privacy-first legal assistance platform.

## Phase 1 status

The current foundation includes:

- Responsive React + TypeScript landing page
- Multi-view application workspace
- FastAPI health endpoint
- Clear placeholders for features that are not implemented yet
- No invented legal advice, lawyer profiles or availability

## Phase 2 status

The authentication foundation includes:

- SQLite user and legal-matter tables
- Password hashing using PBKDF2-SHA256
- Login, registration and bearer-token sessions
- Protected account and matter endpoints
- User-isolated matter queries
- Login and registration screens

Set `JWT_SECRET` to a strong private value before deployment:

```powershell
$env:JWT_SECRET="replace-with-a-long-random-secret"
```

## Authentication security

- Passwords use Argon2id through Passlib.
- Browser sessions use signed JWT values in HttpOnly cookies.
- State-changing requests require a matching `X-CSRF-Token` and CSRF cookie.
- Authentication endpoints have an in-memory per-IP/per-route attempt limit.
- Matter queries filter by the server-authenticated user ID.
- Production requires `ENVIRONMENT=production`, a strong `JWT_SECRET`, HTTPS and `Secure` cookies.
- Tokens are never stored in localStorage or frontend application code.
- Password reset is pending until a verified email-delivery provider is configured.

## Phase 2 test command

```powershell
cd backend
python -m pytest test_auth.py -q
```

## Phase 3 status

The chat foundation includes:

- User-owned conversations stored in SQLite
- Persistent user and assistant messages
- Chat history and conversation details
- Delete-chat behavior
- Contextual guided follow-up questions
- Cross-user conversation isolation
- CSRF-protected chat mutations

The assistant is currently a guided local organizer, not an AI legal adviser or a
source-grounded legal answer engine. Full AI generation begins in later phases.

## Phase 3 test command

```powershell
cd backend
python -m pytest test_chat.py test_auth.py -q
```

## Live integration status

Real database-backed operations now include:

- Registration and login with HttpOnly cookie sessions
- Database-aware health reporting
- Conversation and message CRUD
- Private text/PDF/DOCX/image document storage and extraction
- Document retrieval and deletion
- Demo lawyer search, availability and double-booking protection
- Consultation booking, history and cancellation

The lawyer directory filters demo profiles by selected case area (including cybercrime/banking fraud) and city, then shows only those profiles' generated demo slots. The selected case area is checked again by the booking API and stored with the booking. These are simulated profiles and appointments; live lawyer verification, schedules, and booking are not configured, so the UI does not represent them as real availability.

A real AI response requires `LLM_API_KEY` and `LLM_MODEL` in the backend environment.
When not configured, chat endpoints return `503` with an explicit configuration error.
They do not return fabricated assistant responses.
For Groq, set `LLM_PROVIDER=groq`,
`LLM_BASE_URL=https://api.groq.com/openai/v1`,
`LLM_MODEL=openai/gpt-oss-120b`, and either `LLM_API_KEY` or `GROQ_API_KEY`
in `backend/.env`. Never place the key in React.

PDF, DOCX and text uploads are extracted by the backend. Scanned PDFs are rendered page by page and sent through Tesseract OCR; JPG and PNG files also require Tesseract. Install the backend requirements so PyMuPDF is available. If Tesseract is not on PATH, set `TESSERACT_CMD` in `backend/.env` to its executable, for example:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

Restart FastAPI after installing OCR. When OCR is unavailable for a scan-only file, upload returns a clear error instead of pretending that the document was read. Mixed PDFs can still be analyzed from extractable text, but the UI warns if scanned pages were skipped.

## Grounded legal retrieval (RAG)

The chat now has a local sparse-vector and retrieval pipeline:

- The backend creates normalized word and two-word-phrase vectors using only the Python standard library; no embedding service or model download is needed.
- SQLite stores text chunks, vectors, source URL, page/section locator, and the operator-supplied verification date.
- Retrieval ranks official legal passages and the current user's own uploaded-document passages separately.
- Other users' private-document chunks are excluded in the database query.
- Answers receive only retrieved legal passages, and generated `[S#]` citations are checked against the retrieved source IDs.
- The chat links to the exact indexed official source and displays its page/section locator, not a generic portal homepage.
- Indexed sources record their declared jurisdiction so mismatched state material can be excluded.

This initial local vectorizer matches words and phrases; it is not a neural semantic embedding model, so it may miss passages expressed with different terminology. No legal corpus is bundled with the project. Until official documents are indexed, chat reports that it could not retrieve a matching official passage and limits itself to general orientation. It must not be treated as verified legal advice. The import command accepts only HTTPS URLs on `.gov.in`, `.nic.in`, or the Supreme Court of India domain. Download the source document yourself from its official page and verify that the local file matches that source before indexing it.

Index a locally downloaded PDF, DOCX, or TXT from the `backend` directory:

```powershell
python ingest_legal_sources.py --file "C:\path\to\official-act.pdf" --title "Official act title" --source-url "https://www.indiacode.nic.in/<direct-source-url>" --verified-on 2026-12-06 --jurisdiction "India (central)"
```

Replace the example path, title, source URL, and date with the actual document details. Use the date on which you checked that the file matches the official source; it is recorded as provided and is not independently verified by the application. Re-indexing the same official URL replaces its old vector chunks.

To index Supreme Court judgments or official guidance instead, use the direct Indian government or NIC HTTPS URL for that document. Scanned PDFs need OCR before ingestion; the ingestion command extracts text from text-based PDFs and does not silently index an empty scan.

Private uploaded documents are indexed on upload and retrieved only for their authenticated owner. After upload, the frontend automatically requests an AI document analysis. The backend persists the analysis status and result with the document, sends only that document's extracted text as private evidence, and adds matching official legal passages only when available. It distinguishes extracted statements from verified legal rules and displays an actionable error if the AI provider is unavailable. Use **Analyze again** to retry. Deleting a document also deletes its vector chunks and saved analysis.

Each uploaded document now has its own persistent conversation. Follow-up questions use retrieved private evidence only from the selected document, alongside relevant indexed official sources; other documents owned by the same account are excluded from that thread. The uploaded-file event, initial analysis, and later questions and answers are stored in the user's conversation history. Deleting the document also deletes that linked conversation and its messages.

The configured LLM provider receives the extracted excerpt for analysis. Do not upload information you are not comfortable sending to that provider. Long documents are limited to the first 24,000 extracted characters for analysis; the UI still lets you inspect the extracted text. This feature is legal information, not legal advice, and it does not predict case outcomes.

## Multi-agent legal intelligence

The existing chat supports these backend modes:

- **Standard** uses one provider call and source retrieval.
- **AI Council** uses specialist analysis for complex questions; simple questions do not trigger every agent.
- **Debate Mode** adds a clearly hypothetical counterargument.
- **What-If Simulator** re-runs analysis with the changed facts labeled as hypothetical.
- **Cross-Examination** asks one follow-up at a time and uses the existing conversation history to avoid repeats.
- **Legal Risk Radar** flags possible deadlines, evidence gaps, old source checks, and unknown jurisdiction. It does not estimate case outcomes.
- **Simple**, **Detailed**, and **Professional preparation** explanation styles affect the final response.

The Python orchestrator in `backend/agents.py` coordinates five bounded roles: Indian legal research, user-authorized evidence analysis, counterargument analysis, deterministic source/citation verification, and chief synthesis. Independent specialist calls run concurrently only for complex questions; the chief produces one answer after verification. Groq GPT-OSS models use strict JSON-schema responses for specialist findings, which prevents ordinary prose responses from breaking evidence analysis. Other providers use their supported JSON mode and the backend validates every result before synthesis. Provider errors are returned explicitly, and there are no automatic retries that could add API cost. Internal prompts and private agent reasoning are not sent to the frontend. The source verifier checks retrieved references, declared jurisdiction, dates, and exact section/article references; it does not independently confirm that the law has not changed after the recorded source-check date.

The composer exposes all modes in the existing chat rather than opening separate chat windows. Agent source passages remain subject to the same authenticated user filters as standard chat.

Run all backend security and integration tests:

```powershell
cd backend
python -m pytest -q
```

## Multilingual chat and voice

The existing legal chat supports English, Kannada, Hindi, Telugu, Tamil, Malayalam, Marathi, Bengali, Gujarati, and Punjabi. The language selector is saved to the signed-in user's profile. **Auto-detect** recognizes supported scripts and common romanized phrases; romanized or code-mixed language detection is approximate, so users can choose a language manually. The selected/detected language is stored on each message, and the backend asks the configured legal-analysis model to answer in that language while preserving legal names, citations, dates, and section numbers.

Voice input uses the browser's microphone permission and `MediaRecorder`, then sends the recording to the authenticated `POST /api/speech/transcribe` endpoint. The backend forwards it to Groq Whisper (`whisper-large-v3`) using the configured backend key. Audio is not stored by LegalEase AI; Groq's handling is subject to its own terms and retention policy. The recognized transcript is placed in the editable message box and is not sent to chat until the user reviews and submits it. The endpoint requires the same session and CSRF protection as other state-changing endpoints, allows recordings up to 20 MB, and rate-limits transcription requests. The browser must support `MediaRecorder` and have microphone permission; localhost and HTTPS are secure contexts in modern browsers.

For transcription, configure `LLM_PROVIDER=groq` and `GROQ_API_KEY` (or `LLM_API_KEY`) in `backend/.env`. The same Groq key can be used for chat if the rest of the LLM settings are configured. Never put provider keys in frontend files. If the transcription provider is missing or unavailable, the UI shows an error and leaves typed chat usable.

Spoken answers use the browser's built-in speech synthesis rather than an external TTS service. Playback is available only when the device/browser has a voice for the answer's language; voice quality and availability vary by operating system. Listen, pause/resume, stop, replay, and speed controls are provided when supported. Written answers remain available if speech playback is unavailable.

Test the language and transcription behavior without sending real audio to a provider:

```powershell
cd backend
python -m pytest test_languages.py test_chat.py test_auth.py -q
```

## Requirements

- Node.js 18 or newer
- Python 3.11+

## Start the frontend

```powershell
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>.

## Start the backend

Open a second terminal:

```powershell
cd backend
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs>.
