# System Architecture — Voice Agentic AI Assistant

## High-Level Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          STREAMLIT FRONTEND                             │
│  ┌──────────────────────────┐   ┌─────────────────────────────────────┐│
│  │   💠 Workspace Tab        │   │   📞 Live Call Tab                  ││
│  │  Push-to-talk mic record  │   │  Continuous mic via sounddevice     ││
│  │  streamlit-mic-recorder   │   │  Energy VAD → utterance segments    ││
│  │  Text terminal input      │   │  RMS level meter, mute window       ││
│  └────────────┬─────────────┘   └──────────────┬──────────────────────┘│
└───────────────┼──────────────────────────────────┼──────────────────────┘
                │  audio bytes / float32 segments  │
                ▼                                  ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         AUDIO PROCESSING LAYER                          │
│                                                                         │
│   ┌────────────────────────────┐   ┌─────────────────────────────────┐ │
│   │       WhisperSTT           │   │          GoogleTTS              │ │
│   │  Magic-byte format detect  │   │  gTTS cloud + pyttsx3 fallback  │ │
│   │  WAV native / ffmpeg other │   │  MD stripping + hash cache      │ │
│   │  Thread-safe singleton     │   │  PyAV for exact duration        │ │
│   └────────────┬───────────────┘   └──────────────┬──────────────────┘ │
└────────────────┼──────────────────────────────────▲──────────────────────┘
                 │ transcript (str)                  │ ai_response (str)
                 ▼                                   │
┌─────────────────────────────────────────────────────────────────────────┐
│                          WORKFLOW MANAGER                               │
│                    (8-Step Orchestration Pipeline)                      │
│                                                                         │
│  Step 1 ──► Clean Text          (RegexProcessor.clean_text)            │
│  Step 2 ──► Extract Entities    (RegexProcessor.extract_entities)      │
│  Step 3 ──► Detect Signals      (RegexProcessor.get_intent_signals)    │
│  Step 4 ──► Classify Intent     (IntentRouter.classify)                │
│  Step 5 ──► Execute Action      (ActionExecutor.execute)               │
│  Step 6 ──► Generate Response   (GeminiProvider.generate_response)     │
│  Step 7 ──► Update Memory       (ConversationMemory.add_user/asst)     │
│  Step 8 ──► Persist Record      (StorageHandler.save_conversation)     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Component Architecture

### 1. Frontend Layer (`app/main.py`)

```
Streamlit UI
├── @st.cache_resource  (shared across all users / sessions)
│   ├── GeminiProvider       ← expensive: API client init
│   ├── IntentRouter         ← holds LLM reference
│   ├── RegexProcessor       ← compiled patterns (fast)
│   ├── StorageHandler       ← file I/O
│   ├── WhisperSTT           ← model singleton (heavy; pre-loaded at startup)
│   ├── GoogleTTS            ← gTTS client + disk cache
│   └── SessionManager       ← UUID factory
│
└── st.session_state  (isolated per browser tab / user)
    ├── ConversationMemory   ← rolling deque (user-specific)
    ├── Session              ← UUID + pending_action state
    ├── chat_log[]           ← display history (shared between both tabs)
    ├── call_active          ← bool: is Live Call running?
    ├── call_recorder        ← LiveCallRecorder instance (persists across reruns)
    ├── call_muted_until     ← epoch float: don't listen before this time
    └── call_pending_audio   ← path to TTS file queued for autoplay
```

**Key design:** Expensive, stateless resources are shared. Stateful (memory, session, call state) are per-user.

---

### 2. Live Call System (`app/main.py` — `LiveCallRecorder`)

```
LiveCallRecorder
│
├── sd.InputStream (sounddevice)
│   ├── samplerate = 16 000 Hz  ← Whisper native; no resampling needed
│   ├── channels   = 1          ← mono
│   ├── dtype      = float32    ← [-1, 1] normalised
│   └── blocksize  = 1 600      ← 100 ms per callback chunk
│
├── _callback() [audio thread]
│   ├── Compute RMS of 100 ms block
│   ├── rms > energy_threshold → _speaking = True, buffer.append(block)
│   ├── _speaking + silence ≥ 1.2 s → concat buffer → result_queue.put(segment)
│   └── debug dict updated every block (polled by UI at 3 fps)
│
└── result_queue (thread-safe queue.Queue)
    └── Streamlit main thread calls get_nowait() on each rerun
         └── → WhisperSTT.transcribe(segment) → WorkflowManager.process()
              └── TTS → autoplay → set call_muted_until → drain() → resume

Rerun polling pattern (replaces blocking while loop):
  time.sleep(0.3) → st.rerun()   [~3 fps, preserves button interactivity]

Echo prevention:
  call_muted_until = time.time() + tts_duration
  drain() clears buffer + queue while TTS plays
```

---

### 3. Audio Format Detection (`app/main.py` — `_detect_audio_suffix`)

```
Browser audio bytes
       │
       ▼ magic-byte inspection
  data[:4] == b'RIFF'            → .wav
  data[0]==0x1A, data[1]==0x45   → .webm  (browsers send Matroska/WebM)
  data[:4] == b'OggS'            → .ogg
  data[:3] == b'ID3' or MP3 sync → .mp3
  fallback                       → .webm

WhisperSTT dispatch:
  .wav  → stdlib wave + numpy (zero ffmpeg dependency)
  other → model.transcribe(file_path) using imageio-ffmpeg bundled binary
```

---

### 4. Regex Engine (`app/regex_engine/`)

```
patterns.py
└── PATTERNS: List[RegexPattern]     ← 16 patterns, sorted by priority
    ├── greeting      (priority 1)   ← hello, hi, hey, namaste…
    ├── farewell      (priority 2)   ← bye, exit, quit…
    ├── email         (priority 3)   ← RFC-5321 compatible
    ├── phone         (priority 4)   ← E.164 + local formats
    ├── date_iso      (priority 5)   ← 2024-05-16
    ├── date_natural  (priority 6)   ← May 16th, 2024
    ├── time          (priority 7)   ← 3:30 PM
    ├── url           (priority 8)   ← https://…
    ├── save_note     (priority 9)   ← save/note/remember this…
    ├── task_command  (priority 10)  ← show/list my tasks
    ├── reminder      (priority 11)  ← remind me/set reminder
    ├── summarize     (priority 12)  ← summarize/tldr
    ├── search        (priority 13)  ← search/find/lookup
    ├── currency      (priority 14)  ← $100 / ₹500 / €200
    ├── priority_kw   (priority 15)  ← urgent/critical/asap
    └── question      (priority 16)  ← who/what/where/when/why/how

processor.py (RegexProcessor)
├── extract_entities()     → { entity_name: [matches], confidence: {name: float} }
├── get_intent_signals()   → [signal_names_found]
├── clean_text()           → normalised string
├── validate_email()       → bool
└── validate_phone()       → bool
```

---

### 5. Intent Classification (`app/intents/`)

```
3-Stage Hybrid Pipeline:

Input text + signals[]
       │
       ▼
┌──────────────────────────────────────────┐
│  Stage 1: Regex Signal Map               │  conf: 0.92
│  "greeting" signal → Intent.GREETING     │  (fastest, deterministic)
└──────────────────────┬───────────────────┘
                       │ no match
                       ▼
┌──────────────────────────────────────────┐
│  Stage 2: Keyword Scan                   │  conf: 0.75
│  "analytics" in text → Intent.ANALYTICS  │  (fast, covers gaps)
└──────────────────────┬───────────────────┘
                       │ no match
                       ▼
┌──────────────────────────────────────────┐
│  Stage 3: Gemini LLM Fallback            │  conf: 0.70
│  "classify this into [intents]"          │  (accurate, slower)
└──────────────────────┬───────────────────┘
                       │ still no match
                       ▼
                Intent.QUESTION_ANSWER      conf: 0.40

Intent Enum values:
  greeting | save_note | show_tasks | summarize | reminder
  question_answering | search | analytics | farewell | unknown
```

---

### 6. Agentic Action Layer (`app/agents/`)

```
ActionExecutor (dispatch table pattern)
├── _handle_greeting()       → pre-built response
├── _handle_farewell()       → pre-built response
├── _handle_save_note()      ──► CONDITIONAL FLOW
│       if note_content exists → save to CSV, respond
│       if empty              → set session.pending_action = "save_note"
│                               return followup_prompt (multi-turn)
├── _handle_show_tasks()     → StorageHandler.get_tasks() → format list
├── _handle_summarize()      → ConversationMemory.get_context_string()
│                              → Gemini "summarise in 3 bullets"
├── _handle_reminder()       ──► CONDITIONAL FLOW
│       if date/time in entities → save REMINDER note
│       if missing              → set session.pending_action = "reminder"
│                                 return followup_prompt (multi-turn)
├── _handle_search()         → StorageHandler.search_history() (vectorised)
├── _handle_analytics()      → StorageHandler.get_analytics() (Counter)
└── _resolve_pending()       → resolves multi-turn state from session

WorkflowManager
  ├── Receives: ActionExecutor (DI — not constructed internally)
  └── Returns: ProcessResult dataclass (all fields typed)
```

---

### 7. Memory System (`app/memory/`)

```
ConversationMemory
└── _history: deque[Message]   maxlen = MEMORY_MAX_TURNS * 2
    ├── add_user(content)      → appends Message(role="user")
    ├── add_assistant(content) → appends Message(role="assistant")
    ├── get_context_string()   → "User: …\nAssistant: …"
    ├── get_last_n(n)          → last N messages
    └── clear()                → resets deque + turn count

Session
├── session_id:     str            (UUID4)
├── started_at:     str            (ISO timestamp)
├── pending_action: Optional[str]  ← drives multi-turn flows
└── reset_pending() → clears pending_action
```

---

### 8. Storage Layer (`app/storage/`)

```
ConversationRecord (dataclass)
  ├── user_input          (raw voice transcript)
  ├── cleaned_text        (after RegexProcessor.clean_text)
  ├── detected_intent     (Intent.value string)
  ├── extracted_entities  (JSON string of flat entity dict)
  ├── ai_response         (Gemini output)
  ├── session_id          (UUID4)
  ├── timestamp           (auto: YYYY-MM-DD HH:MM:SS)
  ├── response_time_ms    (float)
  └── confidence          (float 0.0–1.0)

StorageHandler
  ├── save_conversation(record) → append to CSV only          [O(1)]
  ├── generate_xlsx()           → rebuild XLSX on demand      [O(n) once]
  ├── save_note(content)        → append to notes.csv
  ├── get_tasks()               → read all notes
  ├── get_history()             → pd.read_csv()
  ├── search_history(query)     → vectorised str.contains()   [fast]
  ├── filter_by_intent(intent)  → filter() builtin
  ├── sort_history(by, asc)     → df.sort_values()
  └── get_analytics()
        ├── Counter     → intent frequency
        ├── defaultdict → group by date
        └── sorted()    → top-3 intents
```

---

### 9. AI Integration Layer (`app/ai/`)

```
BaseLLMProvider (ABC)
  ├── generate_response()       ← abstract
  └── get_structured_response() ← abstract

GeminiProvider (implements BaseLLMProvider)
  ├── SDK:   google-genai  (replaces deprecated google-generativeai)
  ├── Model: gemini-2.5-flash-lite
  ├── generate_response(prompt, system_instruction, context, mode)
  │     ├── mode: "concise" | "detailed" | "conversational"
  │     └── retry loop (max 3 attempts, exponential back-off)
  │           ├── ClientError 429 / quota → wait + retry
  │           ├── ServerError             → wait + retry
  │           └── other Exception         → log + return error string
  └── _build_system(override, mode) → combined system prompt
      _build_prompt(prompt, context) → context-injected prompt
```

---

### 10. Data Flow — Single Turn (Live Call)

```
User speaks into microphone
    │
    ▼
[sounddevice InputStream] — 100 ms float32 blocks @ 16 kHz
    │
    ▼
[LiveCallRecorder._callback()] — energy-based VAD
    │  rms > threshold for N blocks
    ▼
utterance segment (float32 ndarray, 16 kHz)  → result_queue
    │
    ▼ (Streamlit rerun, ~3 fps)
[WhisperSTT] — model.transcribe(segment, fp16=False)
    │  transcript: "Remind me to call John tomorrow"
    ▼
[WorkflowManager.process()]
    │
    ├─ RegexProcessor.clean_text()
    ├─ RegexProcessor.extract_entities()
    │   └── { "reminder_command": ["Remind me"], "date_natural": ["tomorrow"] }
    ├─ RegexProcessor.get_intent_signals()
    │   └── ["reminder_command"]
    ├─ IntentRouter.classify()
    │   └── Stage 1 hit → Intent.REMINDER (conf=0.92)
    ├─ ActionExecutor.execute()
    │   └── _handle_reminder() → date found → save note
    │       → ActionResult(handled=True, pre_response="⏰ Reminder set for tomorrow.")
    ├─ ConversationMemory.add_user() + add_assistant()
    └─ StorageHandler.save_conversation() → CSV append [O(1)]
         │
         ▼
[GoogleTTS] → response.mp3  (cached by MD5 hash)
    │
    ▼
[_get_audio_duration] — PyAV reads exact frame duration
    │
    ▼
call_muted_until = now + tts_duration   ← mic silenced
call_pending_audio = path               ← queued for next rerun
rec.drain()                             ← clear buffer + queue
    │
    ▼ (next rerun)
<audio autoplay> injected into page    ← user hears response
    │
    ▼ (after mute window)
Mic resumes listening for next utterance
```

---

### 11. Security Architecture

```
Secret Management
  ├── GEMINI_API_KEY: SecretStr  (pydantic)
  │     └── .get_secret_value() called only in GeminiProvider.__init__
  │     └── Never appears in Settings.__repr__ or logs
  │
  └── Logger filter:
        "GEMINI_API_KEY" in record["message"] → block message

Thread Safety
  ├── WhisperSTT._model: class-level singleton
  │     └── threading.Lock() — double-checked locking pattern
  │           Prevents race condition in multi-user Streamlit deployment
  │
  └── LiveCallRecorder
        ├── _callback() runs in sounddevice audio thread
        ├── result_queue: queue.Queue()  ← thread-safe by design
        └── debug dict: Python GIL protects small float/int writes

Input Sanitisation
  └── save_note(content)
        └── strips \n, \r before CSV write → prevents structure corruption
```

---

### 12. File Structure

```
voiceagent/
│
├── app/
│   ├── __init__.py
│   ├── main.py                  ← Streamlit entry + LiveCallRecorder
│   │
│   ├── config/
│   │   └── config.py            ← pydantic-settings singleton
│   │
│   ├── ai/
│   │   ├── base.py              ← BaseLLMProvider (ABC)
│   │   ├── gemini_provider.py   ← Gemini 2.5 Flash Lite (google-genai)
│   │   └── ollama_provider.py   ← Ollama alternative
│   │
│   ├── audio/
│   │   ├── stt.py               ← WhisperSTT (thread-safe, ffmpeg bundle)
│   │   └── tts.py               ← GoogleTTS (gTTS + pyttsx3 fallback)
│   │
│   ├── regex_engine/
│   │   ├── patterns.py          ← 16 RegexPattern objects
│   │   └── processor.py         ← RegexProcessor class
│   │
│   ├── intents/
│   │   ├── models.py            ← Intent enum + IntentResult
│   │   └── router.py            ← 3-stage classifier
│   │
│   ├── agents/
│   │   ├── actions.py           ← ActionExecutor + ActionResult
│   │   └── workflow.py          ← WorkflowManager (8-step pipeline)
│   │
│   ├── memory/
│   │   ├── conversation.py      ← ConversationMemory (deque)
│   │   └── session.py           ← Session + SessionManager
│   │
│   ├── storage/
│   │   ├── models.py            ← ConversationRecord dataclass
│   │   └── handler.py           ← StorageHandler (CSV/XLSX/Notes)
│   │
│   └── utils/
│       ├── logger.py            ← loguru rotating logs
│       └── helpers.py           ← collections utilities
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py              ← sys.path fix for pytest
│   ├── test_regex.py            ← 12 unit tests
│   ├── test_intent_router.py    ← 14 unit tests
│   └── test_storage_handler.py  ← 17 unit tests (55 total, all pass)
│
├── docs/
│   ├── ARCHITECTURE.md          ← this file
│   ├── TOOLS_AND_LIBRARIES.md   ← per-library deep-dive
│   └── PROJECT_GUIDE.md         ← full narrative + interview Q&A
│
├── data/                        ← runtime (gitignored)
│   ├── conversations.csv
│   ├── notes.csv
│   └── audio_responses/         ← TTS MP3 cache
│
├── logs/                        ← runtime (gitignored)
│   └── app.log
│
├── .env                         ← secrets (gitignored)
├── .env.example
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```
