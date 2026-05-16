"""
Voice Agentic AI Assistant — Enterprise Entry Point
"""
import base64
import queue
import sys
import threading
import time
from pathlib import Path

# Streamlit prepends app/ to sys.path; strip it to prevent package shadowing.
_SCRIPT_DIR   = str(Path(__file__).resolve().parent)
_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])

sys.path = [p for p in sys.path if Path(p).resolve() != Path(_SCRIPT_DIR)]
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import os
import tempfile

import av
import numpy as np
import sounddevice as sd
import streamlit as st
from streamlit_mic_recorder import mic_recorder

from app.agents.actions import ActionExecutor
from app.agents.workflow import WorkflowManager
from app.ai.gemini_provider import GeminiProvider
from app.audio.stt import WhisperSTT
from app.audio.tts import GoogleTTS
from app.intents.router import IntentRouter
from app.memory.conversation import ConversationMemory
from app.memory.session import SessionManager
from app.regex_engine.processor import RegexProcessor
from app.storage.handler import StorageHandler
from app.utils.logger import app_logger

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agentic Voice AI | Enterprise",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600&family=JetBrains+Mono&display=swap');

    :root {
        --primary: #6366f1;
        --bg-deep: #020617;
        --card-bg: #1e293b;
        --text-main: #f1f5f9;
        --border: rgba(255,255,255,0.1);
    }

    .stApp { background-color: var(--bg-deep); color: var(--text-main); font-family: 'Outfit', sans-serif; }
    [data-testid="stSidebar"] { background-color: #0f172a; border-right: 1px solid var(--border); }

    h1 {
        font-weight: 700;
        background: linear-gradient(135deg, #fff 0%, #94a3b8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem !important;
    }

    .pro-card {
        background: var(--card-bg);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid var(--border);
        margin-bottom: 1rem;
    }

    [data-testid="stChatMessage"] {
        background: transparent !important;
        border-radius: 12px !important;
        padding: 1.5rem !important;
        margin-bottom: 1rem !important;
        border: 1px solid transparent;
        transition: all 0.2s ease;
    }
    [data-testid="stChatMessage"]:hover {
        border-color: var(--border);
        background: rgba(255,255,255,0.02) !important;
    }

    code { font-family: 'JetBrains Mono', monospace !important; background: #000 !important; color: #22d3ee !important; }

    .step-pill {
        display: inline-flex; align-items: center;
        padding: 4px 12px; border-radius: 9999px;
        background: #334155; border: 1px solid #475569;
        font-size: 11px; font-weight: 600; color: #cbd5e1;
        margin: 2px; text-transform: uppercase; letter-spacing: 0.05em;
    }

    ::-webkit-scrollbar { width: 8px; }
    ::-webkit-scrollbar-track { background: var(--bg-deep); }
    ::-webkit-scrollbar-thumb { background: #334155; border-radius: 10px; }

    [data-testid="stMetricValue"] { font-size: 1.8rem !important; font-weight: 700 !important; color: var(--primary) !important; }

    /* Call UI */
    .call-bubble-user {
        background: rgba(99,102,241,0.18);
        border-left: 4px solid #6366f1;
        padding: 10px 16px;
        border-radius: 0 12px 12px 0;
        margin: 6px 0;
        font-size: 0.95rem;
    }
    .call-bubble-ai {
        background: rgba(168,85,247,0.14);
        border-left: 4px solid #a855f7;
        padding: 10px 16px;
        border-radius: 0 12px 12px 0;
        margin: 6px 0;
        font-size: 0.95rem;
    }
    .call-status {
        display: inline-flex; align-items: center; gap: 8px;
        padding: 8px 18px; border-radius: 999px;
        font-size: 0.9rem; font-weight: 600;
        margin-bottom: 12px;
    }
    .status-listening { background: rgba(34,197,94,0.15); border: 1px solid #22c55e; color: #22c55e; }
    .status-thinking  { background: rgba(234,179,8,0.15);  border: 1px solid #eab308; color: #eab308; }
    .status-speaking  { background: rgba(99,102,241,0.15); border: 1px solid #6366f1; color: #a5b4fc; }
    .status-idle      { background: rgba(148,163,184,0.15);border: 1px solid #64748b; color: #94a3b8; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# Live Call Recorder — captures from system mic via sounddevice
# ═══════════════════════════════════════════════════════════════════════════

_CALL_SR      = 16_000   # Whisper native rate — no resampling needed
_BLOCK_SECS   = 0.1      # 100 ms per callback chunk
_SILENCE_BLKS = 12       # 12 × 100 ms = 1.2 s silence ends an utterance


class LiveCallRecorder:
    """
    Captures system-mic audio in a background thread (sounddevice callback).
    Applies energy-based VAD and enqueues completed utterances for the
    Streamlit main thread to transcribe.

    energy_threshold — writable from the main thread at any time (GIL-safe).
    debug            — dict polled by the main thread for the RMS meter.
    """

    def __init__(self, energy_threshold: float = 0.01):
        self.energy_threshold = energy_threshold
        self.result_queue     = queue.Queue()
        self._buffer: list    = []
        self._speaking        = False
        self._silence_count   = 0
        self._stream          = None
        self.debug = {"rms": 0.0, "speaking": False, "frames": 0, "utterances": 0}

    # ── Public ────────────────────────────────────────────────────────────

    def start(self) -> None:
        block = int(_CALL_SR * _BLOCK_SECS)
        self._stream = sd.InputStream(
            samplerate=_CALL_SR,
            channels=1,
            dtype="float32",
            blocksize=block,
            callback=self._callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def drain(self) -> None:
        """Discard buffered + queued audio (call while TTS plays to avoid echo)."""
        self._buffer        = []
        self._speaking      = False
        self._silence_count = 0
        self.debug["speaking"] = False
        while not self.result_queue.empty():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                break

    # ── Sounddevice callback (runs in audio thread) ───────────────────────

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        pcm = indata[:, 0]                                    # mono float32
        rms = float(np.sqrt(np.mean(pcm ** 2)))
        self.debug["rms"]    = rms
        self.debug["frames"] += 1

        if rms > self.energy_threshold:
            self._speaking      = True
            self._silence_count = 0
            self._buffer.append(pcm.copy())
            self.debug["speaking"] = True
        elif self._speaking:
            self._buffer.append(pcm.copy())
            self._silence_count += 1
            if self._silence_count >= _SILENCE_BLKS:
                segment = np.concatenate(self._buffer)
                self.result_queue.put(segment)
                self.debug["utterances"] += 1
                self._buffer        = []
                self._speaking      = False
                self._silence_count = 0
                self.debug["speaking"] = False
        else:
            self.debug["speaking"] = False


# ═══════════════════════════════════════════════════════════════════════════
# Helper functions
# ═══════════════════════════════════════════════════════════════════════════

def _detect_audio_suffix(data: bytes) -> str:
    """Infer file extension from magic bytes (browsers send WebM, not WAV)."""
    if data[:4] == b'RIFF':
        return '.wav'
    if len(data) > 3 and data[0] == 0x1A and data[1] == 0x45:
        return '.webm'
    if data[:4] == b'OggS':
        return '.ogg'
    if data[:3] == b'ID3' or (len(data) > 1 and data[0] == 0xFF and data[1] in (0xFB, 0xF3, 0xF2)):
        return '.mp3'
    return '.webm'


def _transcribe_bytes(audio_bytes: bytes):
    """Save audio bytes to a correctly-typed temp file and transcribe."""
    suffix = _detect_audio_suffix(audio_bytes)
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(audio_bytes)
        tmp.close()
        return shared['stt'].transcribe(tmp.name)
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def _autoplay_audio(placeholder, file_path: str) -> None:
    """Render a visible audio player with autoplay in the given placeholder.

    Visible (not display:none) because many browsers block autoplay on hidden
    elements; a visible player also lets the user replay manually.
    """
    try:
        with open(file_path, 'rb') as f:
            b64 = base64.b64encode(f.read()).decode()
        ext  = Path(file_path).suffix.lstrip('.')
        mime = 'audio/mpeg' if ext == 'mp3' else f'audio/{ext}'
        placeholder.markdown(
            f'<audio controls autoplay style="width:100%;margin-top:6px;">'
            f'<source src="data:{mime};base64,{b64}" type="{mime}"></audio>',
            unsafe_allow_html=True,
        )
    except Exception:
        pass


def _get_audio_duration(file_path: str, fallback_text: str = "") -> float:
    """Return the actual audio duration in seconds using av (accurate).
    Falls back to word-count estimate if the file can't be opened.
    """
    try:
        container = av.open(file_path)
        if container.duration:
            secs = float(container.duration) / 1_000_000   # microseconds → s
            container.close()
            return secs + 0.4                               # small tail buffer
        container.close()
    except Exception:
        pass
    # Fallback: ~150 wpm (gTTS default speed)
    return max(2.5, len(fallback_text.split()) / 2.5)



def _render_call_bubbles(turns: list) -> None:
    for t in turns:
        st.markdown(
            f"<div class='call-bubble-user'>👤 <b>You:</b> {t['user']}</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='call-bubble-ai'>🤖 <b>Agent:</b> {t['assistant']}</div>",
            unsafe_allow_html=True,
        )


def _call_status(placeholder, css_class: str, icon: str, text: str) -> None:
    placeholder.markdown(
        f"<div class='call-status {css_class}'>{icon} {text}</div>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Cached singletons
# ═══════════════════════════════════════════════════════════════════════════

@st.cache_resource
def build_stateless() -> dict:
    llm = GeminiProvider()
    stt = WhisperSTT()
    stt._get_model()    # pre-load Whisper so the first live-call utterance has no delay
    return dict(
        llm=llm,
        router=IntentRouter(llm_provider=llm),
        regex=RegexProcessor(),
        storage=StorageHandler(),
        stt=stt,
        tts=GoogleTTS(),
        sess_mgr=SessionManager(),
    )


try:
    shared = build_stateless()
except Exception as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()


# ═══════════════════════════════════════════════════════════════════════════
# Per-session state
# ═══════════════════════════════════════════════════════════════════════════

if "memory"   not in st.session_state:
    st.session_state.memory   = ConversationMemory()
if "session"  not in st.session_state:
    st.session_state.session  = shared["sess_mgr"].create_session()
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []
# Live call state
if "call_active"        not in st.session_state:
    st.session_state.call_active        = False
if "call_recorder"      not in st.session_state:
    st.session_state.call_recorder      = None
if "call_muted_until"   not in st.session_state:
    st.session_state.call_muted_until   = 0.0   # epoch time; don't listen before this
if "call_pending_audio" not in st.session_state:
    st.session_state.call_pending_audio = None

if "workflow" not in st.session_state:
    _mem = st.session_state.memory
    st.session_state.actions  = ActionExecutor(shared["storage"], shared["llm"], _mem)
    st.session_state.workflow = WorkflowManager(
        shared["llm"], shared["router"], shared["regex"],
        _mem, shared["storage"], st.session_state.actions,
    )

workflow = st.session_state.workflow
_session = st.session_state.session


# ═══════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=60)
    st.title("Orchestrator")
    st.caption("v2.3.0-Enterprise • Stable")

    st.markdown("---")
    with st.expander("📡 Process Pipeline", expanded=True):
        for s in ["STT Engine", "Sanitizer", "Regex Extractor",
                  "Signal Watcher", "Hybrid Router", "Action Core",
                  "Gemini 2.5 Flash", "Persistence"]:
            st.markdown(f"<span class='step-pill'>• {s}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📊 Session Intelligence")
    analytics = shared["storage"].get_analytics()
    if analytics:
        c1, c2 = st.columns(2)
        c1.metric("Requests", analytics.get("total_interactions", 0))
        c2.metric("Latency",  f"{analytics.get('avg_response_time_ms', 0):.0f}ms")
        dist = analytics.get("intent_distribution", {})
        if dist:
            import pandas as pd
            st.bar_chart(pd.Series(dist), height=150, use_container_width=True)

    st.markdown("---")
    st.subheader("⚙️ Control Plane")
    if st.button("🗑️ Purge Buffer", use_container_width=True, type="secondary"):
        st.session_state.memory.clear()
        st.session_state.chat_log = []
        st.rerun()
    if st.button("🌐 Reset Environment", use_container_width=True, type="primary"):
        st.session_state.session  = shared["sess_mgr"].create_session()
        st.session_state.memory   = ConversationMemory()
        st.session_state.chat_log = []
        st.session_state.pop("workflow", None)
        st.session_state.pop("actions",  None)
        st.rerun()

    st.markdown("---")
    st.caption(f"Kernel ID: `{_session.session_id[:12]}`")


# ═══════════════════════════════════════════════════════════════════════════
# Main area
# ═══════════════════════════════════════════════════════════════════════════

st.title("Agentic Workspace")

tab_workspace, tab_call = st.tabs(["💠 Workspace", "📞 Live Call"])


# ───────────────────────────────────────────────────────────────────────────
# TAB 1 — Workspace  (text + push-to-talk voice)
# ───────────────────────────────────────────────────────────────────────────

with tab_workspace:
    c_main, c_util = st.columns([2.5, 1], gap="medium")

    with c_main:
        st.markdown("Ready for command input via audio or text protocol.")

        for turn in st.session_state.chat_log:
            with st.chat_message("user",      avatar="https://img.icons8.com/fluency/48/user-male-circle.png"):
                st.write(turn["user"])
            with st.chat_message("assistant", avatar="https://img.icons8.com/fluency/48/bot.png"):
                st.markdown(turn["assistant"])
                if turn.get("audio"):
                    st.audio(turn["audio"])

        st.markdown("<br><br>", unsafe_allow_html=True)

        with st.container():
            input_type = st.segmented_control(
                "Protocol", ["Voice", "Terminal"],
                default="Voice", label_visibility="collapsed",
            )
            ws_input = None

            if input_type == "Voice":
                audio_data = mic_recorder(
                    start_prompt="💠 Initialize Voice Link",
                    stop_prompt="📡 Transmit Signal",
                    key="mic_workspace",
                )
                if audio_data:
                    with st.spinner("Decoding transmission..."):
                        ws_input, err = _transcribe_bytes(audio_data["bytes"])
                    if err:
                        st.error(err)
                    elif ws_input:
                        st.toast(f"Transcribed: {ws_input[:40]}...")
            else:
                with st.form("terminal_form", clear_on_submit=True):
                    typed = st.text_input("Execute Command...", placeholder="e.g., 'Save note: Q3 strategy review'")
                    if st.form_submit_button("Execute ↵", use_container_width=True):
                        ws_input = typed.strip() or None

        if ws_input:
            with st.spinner("Processing through pipeline..."):
                res   = workflow.process(ws_input, _session)
                audio = shared["tts"].generate_speech(res.ai_response)
            st.session_state.chat_log.append({
                "user": ws_input, "assistant": res.ai_response,
                "intent": res.detected_intent, "confidence": res.confidence,
                "entities": res.entities, "audio": audio, "followup": res.needs_followup,
            })
            st.toast(f"Executed: {res.detected_intent}", icon="✅")
            st.rerun()

    with c_util:
        st.subheader("System Logs")
        if st.session_state.chat_log:
            last = st.session_state.chat_log[-1]
            st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
            st.caption("LATEST INTENT")
            st.write(f"### {last['intent']}")
            st.progress(last['confidence'], text=f"Confidence: {last['confidence']*100:.1f}%")
            st.markdown("</div>", unsafe_allow_html=True)
            if last.get("entities"):
                st.markdown("<div class='pro-card'>", unsafe_allow_html=True)
                st.caption("IDENTIFIED ENTITIES")
                st.json(last["entities"])
                st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("Awaiting input to populate telemetry.")

        st.markdown("---")
        st.subheader("Data Export")
        hist = shared["storage"].get_history()
        if not hist.empty:
            st.download_button("Export CSV", hist.to_csv().encode(), "history.csv", use_container_width=True)
            if st.button("Generate Excel Report", use_container_width=True):
                xl = shared["storage"].generate_xlsx()
                if xl:
                    with open(xl, "rb") as f:
                        st.download_button("Download .XLSX", f.read(), "report.xlsx")


# ───────────────────────────────────────────────────────────────────────────
# TAB 2 — Live Call  (system mic via sounddevice, true 1-to-1)
# ───────────────────────────────────────────────────────────────────────────

with tab_call:
    st.markdown(
        "**True 1-to-1 voice call** — click **Start Call**, speak naturally. "
        "The agent listens, detects when you stop, responds with voice, then listens again."
    )

    # ── Sensitivity slider ─────────────────────────────────────────────────
    sc1, sc2 = st.columns([2, 3])
    with sc1:
        sensitivity = st.slider(
            "Mic sensitivity",
            min_value=0.002, max_value=0.060,
            value=0.010, step=0.002,
            format="%.3f",
            help="Lower = picks up quieter voice.  Raise if noise triggers false starts.",
        )
    with sc2:
        st.caption(
            "Watch the **Level** bar once the call starts. "
            "Your voice should push the bar into the green zone and show **● SPEECH**. "
            "Background idle should be well below the threshold line."
        )

    # ── Start / Stop buttons ───────────────────────────────────────────────
    btn_col1, btn_col2, _ = st.columns([1, 1, 3])
    with btn_col1:
        if not st.session_state.call_active:
            if st.button("📞 Start Call", type="primary", use_container_width=True):
                rec = LiveCallRecorder(energy_threshold=sensitivity)
                rec.start()
                st.session_state.call_recorder    = rec
                st.session_state.call_active      = True
                st.session_state.call_muted_until = 0.0
                st.rerun()
    with btn_col2:
        if st.session_state.call_active:
            if st.button("📵 End Call", type="secondary", use_container_width=True):
                st.session_state.call_recorder.stop()
                st.session_state.call_active      = False
                st.session_state.call_recorder    = None
                st.session_state.call_pending_audio = None
                st.rerun()

    # ── Active call UI (rendered on every rerun while call is live) ────────
    if st.session_state.call_active:
        rec = st.session_state.call_recorder
        if rec is None:
            st.error("Recorder lost — please end and restart the call.")
            st.stop()

        # Sync sensitivity slider → recorder
        rec.energy_threshold = sensitivity

        st.markdown("---")

        # ── Live RMS meter ────────────────────────────────────────────────
        dbg       = rec.debug
        rms_now   = dbg["rms"]
        speaking  = dbg["speaking"]
        thresh    = sensitivity
        bar_fill  = min(1.0, rms_now / max(thresh * 5, 0.001))
        filled    = int(bar_fill * 28)
        empty_b   = 28 - filled
        bar_color = "#22c55e" if speaking else "#475569"
        muted     = time.time() < st.session_state.call_muted_until
        state_txt = "🔊 AGENT SPEAKING" if muted else ("● SPEECH DETECTED" if speaking else "○ listening…")
        state_css = "#6366f1" if muted else ("#22c55e" if speaking else "#64748b")

        st.markdown(
            f"<div style='font-family:monospace;font-size:0.82rem;background:#1e293b;"
            f"padding:8px 14px;border-radius:8px;margin:4px 0;color:#94a3b8'>"
            f"🎤 <span style='color:{bar_color}'>{'█'*filled}{'░'*empty_b}</span>"
            f"  <b style='color:#e2e8f0'>{rms_now:.4f}</b>"
            f"  │ thresh <b>{thresh:.3f}</b>"
            f"  │ <span style='color:{state_css}'><b>{state_txt}</b></span>"
            f"  │ utts:{dbg['utterances']}"
            f"</div>",
            unsafe_allow_html=True,
        )

        # ── Conversation history ──────────────────────────────────────────
        if st.session_state.chat_log:
            with st.container(height=340, border=False):
                _render_call_bubbles(st.session_state.chat_log[-10:])

        # ── Auto-play pending TTS audio ───────────────────────────────────
        if st.session_state.call_pending_audio:
            _autoplay_audio(st.empty(), st.session_state.call_pending_audio)
            st.session_state.call_pending_audio = None

        # ── Process new utterance if not in TTS mute window ───────────────
        if time.time() >= st.session_state.call_muted_until:
            try:
                segment = rec.result_queue.get_nowait()   # float32 @ 16 kHz

                with st.spinner("Transcribing…"):
                    model  = shared["stt"]._get_model()
                    result = model.transcribe(segment, fp16=False)
                    text   = result.get("text", "").strip()

                if text:
                    with st.spinner(f'You said: "{text}" — thinking…'):
                        res        = workflow.process(text, _session)
                        audio_path = shared["tts"].generate_speech(res.ai_response)

                    st.session_state.chat_log.append({
                        "user":       text,
                        "assistant":  res.ai_response,
                        "intent":     res.detected_intent,
                        "confidence": res.confidence,
                        "entities":   res.entities,
                        "audio":      audio_path,
                        "followup":   res.needs_followup,
                    })

                    if audio_path:
                        tts_dur = _get_audio_duration(audio_path, res.ai_response)
                        st.session_state.call_muted_until   = time.time() + tts_dur
                        st.session_state.call_pending_audio = audio_path
                        rec.drain()   # discard mic captured while TTS plays

                    st.rerun()

            except queue.Empty:
                pass   # no utterance ready yet

        # ── Poll loop: rerun every 300 ms to update the RMS meter ─────────
        time.sleep(0.3)
        st.rerun()

    else:
        # Not in a call
        if st.session_state.chat_log:
            st.markdown("**Previous conversation:**")
            _render_call_bubbles(st.session_state.chat_log[-6:])
        else:
            st.info("Click **📞 Start Call** to begin.")
