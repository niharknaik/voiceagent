# Voice Agentic AI Assistant

A production-grade intelligent voice assistant built in Python. Accepts voice or text input, processes it through a regex/intent engine, queries Google Gemini AI, speaks the response aloud, and persists every interaction to CSV/XLSX for analytics. Includes a true hands-free **Live Call** mode for continuous 1-to-1 voice conversations.

---

## Features

- **Push-to-Talk Voice Input** — Browser mic recording via `streamlit-mic-recorder`; magic-byte format detection handles WAV, WebM, OGG, and MP3 from any browser
- **Live Call Mode** — Continuous 1-to-1 voice conversation via `sounddevice`; energy-based VAD auto-detects speech start/end, no button pressing required
- **Speech-to-Text** — OpenAI Whisper (`base` model, thread-safe singleton, pre-loaded at startup)
- **Regex Engine** — 16 named patterns: emails, phones, dates, URLs, commands, greetings, and more
- **Intent Detection** — 3-stage hybrid: rule-based → keyword → Gemini LLM fallback
- **Agentic Workflow** — Multi-turn flows for save-note, reminders, task listing, summarisation
- **AI Responses** — Google Gemini 2.5 Flash Lite (`google-genai` SDK) with retry/back-off and concise/detailed/conversational modes
- **Text-to-Speech** — gTTS (cloud) with automatic pyttsx3 offline fallback; MD stripped before speaking; responses cached by content hash
- **Echo Prevention** — Mic is muted during TTS playback; buffer drained before re-listening
- **Persistent Storage** — CSV append-only writes (O(1)); XLSX generated on demand
- **Analytics Dashboard** — Intent distribution, response time, interaction history
- **Enterprise Logging** — Loguru with 10 MB rotating files; API key filtered from all log output

---

## Architecture

```
User Voice / Text Input
        │
        ▼
┌────────────────────────┐
│  Audio Layer           │
│  WhisperSTT (Whisper)  │  Audio bytes → transcript
│  LiveCallRecorder (sd) │  Continuous mic → utterance segments
└──────┬─────────────────┘
       │ text
       ▼
┌───────────────────────────┐
│   RegexProcessor          │  Extract entities (email, phone, date, URL…)
│   + IntentRouter          │  Classify intent: rule → keyword → Gemini LLM
└──────┬────────────────────┘
       │ IntentResult + entities
       ▼
┌───────────────────────────┐
│   WorkflowManager         │  8-step orchestration pipeline
└──────┬────────────────────┘
       │
       ├─── ActionExecutor ──► conditional agentic flows
       │                        (save note, show tasks, summarise, reminder)
       │
       ├─── GeminiProvider ──► gemini-2.5-flash-lite via google-genai SDK
       │    (OllamaProvider)    with retry + rate-limit handling
       │
       ├─── ConversationMemory ► rolling deque context window
       │
       └─── StorageHandler ──► CSV append → XLSX on demand (pandas)
                │
                ▼
        ┌───────────────┐
        │  GoogleTTS    │  text → MP3 (gTTS) or WAV (pyttsx3 fallback)
        └───────────────┘
                │
                ▼
        Streamlit UI
        ├── 💠 Workspace tab  (push-to-talk + text)
        └── 📞 Live Call tab  (continuous mic, RMS meter, auto-play TTS)
```

**Data flow per turn:**
1. Clean & sanitise text
2. Extract entities (regex)
3. Detect intent signals (regex)
4. Classify intent (rule / keyword / LLM)
5. Execute action (conditional agentic logic)
6. Generate LLM response (if not pre-handled)
7. Update conversation memory
8. Persist to CSV

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.11+ |
| Frontend | Streamlit |
| Push-to-Talk STT | streamlit-mic-recorder + OpenAI Whisper |
| Live Call Mic | sounddevice (PortAudio) + energy-based VAD |
| Text-to-Speech | gTTS + pyttsx3 (fallback) |
| TTS Duration | PyAV (av) — exact frame-level measurement |
| Audio Decoding | imageio-ffmpeg (bundled ffmpeg binary) |
| LLM (primary) | Google Gemini 2.5 Flash Lite (`google-genai` SDK) |
| LLM (alternative) | Ollama (Mistral / Llama 3) |
| Data | Pandas, Openpyxl |
| Logging | Loguru |
| Config | Pydantic-Settings, python-dotenv |

---

## Getting Started

### Prerequisites

- Python 3.11+
- A Google Gemini API key — [Get one free at Google AI Studio](https://aistudio.google.com/)
- **Windows:** Microsoft Visual C++ redistributable (required by Whisper's PyTorch dependency)
- A working microphone (required for both voice modes)

### Installation

```bash
git clone <your-repo-url>
cd voiceagent
pip install -r requirements.txt
```

### Configuration

```bash
cp .env.example .env
# Edit .env and set your key:
# GEMINI_API_KEY=your_actual_key_here
```

### Run

```bash
streamlit run app/main.py
```

The app opens at `http://localhost:8501`.

---

## Two Voice Modes

### Workspace Tab — Push-to-Talk
Click **Initialize Voice Link**, speak, then click **Transmit Signal**. The audio is transcribed and processed. Good for single queries.

### Live Call Tab — Continuous (True 1-to-1)
1. Adjust the **Mic sensitivity** slider (default 0.010; lower picks up quieter speech)
2. Click **📞 Start Call**
3. Watch the RMS bar — your voice pushes it into the green zone (**● SPEECH DETECTED**)
4. Stop speaking — after 1.2 s silence the utterance is transcribed and sent to Gemini
5. The response is spoken aloud automatically; the mic mutes during playback, then resumes
6. Click **📵 End Call** to stop

---

## Demo Script

| Step | Input | What to show |
|------|-------|-------------|
| 1 | `Hello!` | Greeting intent detected (rule-based, 0.92 confidence) |
| 2 | `Save this note: Review the project deadline` | Note saved, entities panel |
| 3 | `Show my tasks` | Task list retrieved from notes.csv |
| 4 | `Remind me on 2025-06-01 at 10:00 AM` | Date/time entities extracted, reminder saved |
| 5 | `Summarize our conversation` | LLM-generated 3-bullet summary of context |
| 6 | `What is machine learning?` | LLM fallback, question_answering intent |
| 7 | `Search for machine learning` | History search, results count |
| 8 | Sidebar → Analytics | Intent bar chart, avg response time |
| 9 | Sidebar → Download CSV | Exported conversation history |
| 10 | Live Call tab → Start Call → speak naturally | Continuous voice loop, RMS meter |

---

## Project Structure

```
voiceagent/
├── app/
│   ├── agents/
│   │   ├── actions.py          # ActionExecutor — agentic conditional flows
│   │   └── workflow.py         # WorkflowManager — 8-step pipeline orchestrator
│   ├── ai/
│   │   ├── base.py             # BaseLLMProvider abstract interface
│   │   ├── gemini_provider.py  # Gemini 2.5 Flash Lite (google-genai SDK)
│   │   └── ollama_provider.py  # Ollama (Mistral/Llama) open-source alternative
│   ├── audio/
│   │   ├── stt.py              # WhisperSTT — thread-safe lazy model loading + ffmpeg bundle
│   │   └── tts.py              # GoogleTTS — gTTS + pyttsx3 offline fallback
│   ├── config/
│   │   └── config.py           # Pydantic Settings — SecretStr, path resolution
│   ├── intents/
│   │   ├── models.py           # Intent enum + IntentResult dataclass
│   │   └── router.py           # 3-stage intent classifier
│   ├── memory/
│   │   ├── conversation.py     # Rolling deque-based conversation memory
│   │   └── session.py          # Session UUID + pending_action state
│   ├── regex_engine/
│   │   ├── patterns.py         # 16 named RegexPattern definitions
│   │   └── processor.py        # RegexProcessor — extraction + confidence scoring
│   ├── storage/
│   │   ├── handler.py          # CSV/XLSX persistence, search, analytics
│   │   └── models.py           # ConversationRecord dataclass
│   ├── utils/
│   │   ├── helpers.py          # Counter, defaultdict, sorted(), filter() demos
│   │   └── logger.py           # Loguru rotating logger
│   └── main.py                 # Streamlit entry point + LiveCallRecorder
├── data/                       # Auto-created: CSVs, audio cache
├── logs/                       # Auto-created: rotating log files
├── tests/
│   ├── conftest.py
│   ├── test_intent_router.py
│   ├── test_regex.py
│   └── test_storage_handler.py
├── docs/
│   ├── ARCHITECTURE.md
│   ├── TOOLS_AND_LIBRARIES.md
│   └── PROJECT_GUIDE.md
├── .env.example
├── requirements.txt
└── README.md
```

---

## Running Tests

```bash
pytest tests/ -v
```

Test coverage:
- `test_regex.py` — 12 tests for entity extraction, validation, confidence scoring
- `test_intent_router.py` — 14 tests for all 3 classification stages + LLM mock
- `test_storage_handler.py` — 17 tests for CSV persistence, search, analytics, notes

All 55 tests pass on the current build (Python 3.14, Windows 11).

---

## Switching to Ollama (Offline / Open-Source)

To run without a Gemini API key using a local model:

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull a model
ollama pull mistral

# Start the server
ollama serve
```

Then in `app/main.py`, change:
```python
# from app.ai.gemini_provider import GeminiProvider
from app.ai.ollama_provider import OllamaProvider

# In build_stateless():
llm = OllamaProvider(model="mistral")
```

---

## Known Limitations

- **gTTS requires internet.** Offline fallback via pyttsx3 activates automatically if gTTS fails.
- **Whisper cold-start:** The `base` model (~74 MB) loads at app startup (~20–30 s). Subsequent calls are instant.
- **Live Call is local-only.** `sounddevice` uses the system's PortAudio drivers and only works when the server runs on the user's machine (local deployment). Cloud deployment requires browser-based mic (WebRTC).
- **Reminder scheduling is persistence-only.** Reminders are saved to notes.csv; no background notification system is wired up.
- **Single-user mode.** Designed for local/single-user use. Shared deployments require per-user session isolation (already handled in `st.session_state`).

---

## Future Improvements

- **Real reminder notifications** — integrate `APScheduler` for timed background alerts
- **Semantic memory** — replace the rolling deque with a vector store (ChromaDB / FAISS)
- **Multi-language support** — Whisper supports 90+ languages; expose as a settings dropdown
- **Streaming LLM responses** — Gemini supports streaming; wire to `st.write_stream` for real-time output
- **Cloud Live Call** — replace `sounddevice` with a WebRTC component for browser-based deployment
- **Speaker diarization** — identify who is speaking in multi-person recording sessions
- **Plugin registry** — `ActionExecutor` handlers are already isolated; expose as a registry for third-party tools

---

**Author:** Nihar K Naik
**Stack:** Python 3.11 · Streamlit · Whisper · Gemini 2.5 Flash Lite · sounddevice · gTTS · Pandas
