"""Voice recitation workflow: record audio, transcribe, and evaluate with LLM."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from agent import LLMClient, get_project_root, load_api_key


QUIT_WORDS = {"q", "quit", "exit"}
MAX_RECORD_SECONDS = 120
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1

VOICE_EVALUATION_SYSTEM_PROMPT = (
    "你是一位中文古诗词背诵评测员。"
    "将标准文本与学生 transcript 进行对比，仅输出严格 JSON 格式。"
    "必填字段：pass(bool)、score(0-100)、error_list(string[])、suggestion(string)。"
    "允许适度容错：忽略标点和空格，对轻度同音字问题予以容忍。"
)


@dataclass(frozen=True)
class VoiceRecitationResult:
    """Container for voice recitation output."""

    transcript: str
    passed: bool
    score: float
    error_list: list[str]
    suggestion: str
    source: str
    audio_path: str
    transcript_path: str


# Function: load_voice_model_config
# Args:
#   config_path (Path | None): Optional config file path. If None, use project config/models.json.
# Returns:
#   dict[str, str]: Voice model name and base URL.
# Description:
#   Loads and validates voice ASR model settings from the JSON config file.
def load_voice_model_config(config_path: Path | None = None) -> dict[str, str]:
    if config_path is None:
        config_path = get_project_root() / "config" / "models.json"

    if not config_path.exists():
        raise FileNotFoundError(f"Voice model config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as config_file:
        config_data = json.load(config_file)

    voice_model_name = str(config_data.get("VOICE_MODEL_NAME", "")).strip()
    voice_base_url = str(config_data.get("VOICE_MODEL_URL", "")).strip()

    if not voice_model_name:
        raise ValueError("VOICE_MODEL_NAME is required in config/models.json.")
    if not voice_base_url:
        raise ValueError("VOICE_MODEL_URL is required in config/models.json.")

    return {
        "VOICE_MODEL_NAME": voice_model_name,
        "VOICE_MODEL_URL": voice_base_url,
    }


# Function: create_voice_asr_client
# Args:
#   base_url (str): ASR API base URL.
# Returns:
#   OpenAI: OpenAI-compatible ASR client.
# Description:
#   Creates an OpenAI-compatible client configured for the voice ASR endpoint.
def create_voice_asr_client(base_url: str) -> OpenAI:
    api_key = load_api_key()
    return OpenAI(api_key=api_key, base_url=base_url)


# Function: build_voice_artifact_paths
# Args:
#   poem_name (str): Poem name used to build file names.
# Returns:
#   tuple[Path, Path]: WAV path and transcript TXT path.
# Description:
#   Creates deterministic timestamped paths for storing audio and transcript artifacts.
def build_voice_artifact_paths(poem_name: str) -> tuple[Path, Path]:
    safe_poem_name = _safe_file_name(poem_name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = get_project_root() / "log" / "voice_records"
    output_dir.mkdir(parents=True, exist_ok=True)

    wav_path = output_dir / f"{safe_poem_name}_{timestamp}.wav"
    txt_path = output_dir / f"{safe_poem_name}_{timestamp}.txt"
    return wav_path, txt_path


# Function: _safe_file_name
# Args:
#   raw_name (str): Raw file stem candidate.
# Returns:
#   str: Sanitized file stem safe for filesystem usage.
# Description:
#   Removes unsafe characters and keeps file names readable.
def _safe_file_name(raw_name: str) -> str:
    safe_name = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", raw_name).strip("_")
    return safe_name or "poem"


# Function: _wait_for_enter_to_stop
# Args:
#   stop_event (threading.Event): Event used to stop recording when user presses Enter.
# Returns:
#   None: This helper only updates the event state.
# Description:
#   Waits for Enter key and notifies the recorder loop to stop.
def _wait_for_enter_to_stop(stop_event: threading.Event) -> None:
    input()
    stop_event.set()


# Function: _load_audio_dependencies
# Args:
#   None.
# Returns:
#   tuple[Any, Any]: sounddevice module and soundfile module.
# Description:
#   Dynamically imports optional audio dependencies and raises a runtime error when missing.
def _load_audio_dependencies() -> tuple[Any, Any]:
    try:
        import sounddevice as sounddevice_module
        import soundfile as soundfile_module
    except ImportError as exc:
        raise RuntimeError(
            "Missing audio dependencies. Install sounddevice and soundfile before using voice mode."
        ) from exc

    return sounddevice_module, soundfile_module


# Function: _load_pypinyin_dependencies
# Args:
#   None.
# Returns:
#   tuple[Any | None, Any | None]: pypinyin Style and pinyin function when available.
# Description:
#   Dynamically imports pypinyin to support homophone tolerance in fallback scoring.
def _load_pypinyin_dependencies() -> tuple[Any | None, Any | None]:
    try:
        from pypinyin import Style as style_class, pinyin as pinyin_function
    except ImportError:
        return None, None

    return style_class, pinyin_function


# Function: _append_error_log
# Args:
#   stage (str): Pipeline stage name.
#   error (Exception): Raised error instance.
# Returns:
#   None: Appends one line to local error log.
# Description:
#   Writes voice pipeline failures to log/voice_errors.log for troubleshooting.
def _append_error_log(stage: str, error: Exception) -> None:
    log_path = get_project_root() / "log" / "voice_errors.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] [{stage}] {type(error).__name__}: {error}\n"
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(line)


# Function: record_audio_to_wav
# Args:
#   audio_path (Path): Output WAV file path.
#   sample_rate (int): Sampling rate in Hz, valid positive integer.
#   channels (int): Audio channels, valid positive integer.
#   max_seconds (int): Maximum recording duration in seconds, must be > 0.
# Returns:
#   None: Writes audio file to disk.
# Description:
#   Records microphone input until Enter is pressed or timeout is reached.
def record_audio_to_wav(
    audio_path: Path,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    channels: int = AUDIO_CHANNELS,
    max_seconds: int = MAX_RECORD_SECONDS,
) -> None:
    sd_module, sf_module = _load_audio_dependencies()

    if max_seconds <= 0:
        raise ValueError("max_seconds must be greater than 0.")

    chunks: list[np.ndarray] = []
    stop_event = threading.Event()

    def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info
        if status:
            _append_error_log("record_callback", RuntimeError(str(status)))
        chunks.append(indata.copy())

    print(f"开始录音（最长 {max_seconds} 秒）。再次按回车键停止。")
    stopper = threading.Thread(target=_wait_for_enter_to_stop, args=(stop_event,), daemon=True)
    stopper.start()

    start_time = time.monotonic()
    try:
        with sd_module.InputStream(
            samplerate=sample_rate,
            channels=channels,
            dtype="float32",
            callback=callback,
        ):
            while not stop_event.is_set():
                elapsed = time.monotonic() - start_time
                if elapsed >= max_seconds:
                    print(f"已达 {max_seconds} 秒限制，录音已自动停止。")
                    stop_event.set()
                    break
                time.sleep(0.05)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"音频录制失败：{exc}") from exc

    if not chunks:
        raise RuntimeError("未捕获到音频，请检查麦克风权限。")

    audio_data = np.concatenate(chunks, axis=0)
    sf_module.write(file=str(audio_path), data=audio_data, samplerate=sample_rate, subtype="PCM_16")


# Function: transcribe_audio_file
# Args:
#   audio_path (Path): Local WAV path to transcribe.
# Returns:
#   str: Transcribed text from ASR service.
# Description:
#   Sends the audio file to OpenAI-compatible /audio/transcriptions endpoint.
def transcribe_audio_file(audio_path: Path) -> str:
    voice_config = load_voice_model_config()
    client = create_voice_asr_client(base_url=voice_config["VOICE_MODEL_URL"])

    with audio_path.open("rb") as audio_file:
        response = client.audio.transcriptions.create(
            model=voice_config["VOICE_MODEL_NAME"],
            file=audio_file,
            response_format="text",
        )

    if isinstance(response, str):
        transcript = response.strip()
    else:
        transcript = str(getattr(response, "text", "")).strip()

    if not transcript:
        raise RuntimeError("ASR 返回了空白的转录文本。")

    return transcript


# Function: save_transcript_text
# Args:
#   transcript_path (Path): Output text file path.
#   transcript (str): Recognized transcript content.
# Returns:
#   None: Writes transcript to disk.
# Description:
#   Persists transcript for auditing and later review.
def save_transcript_text(transcript_path: Path, transcript: str) -> None:
    transcript_path.write_text(transcript, encoding="utf-8")


# Function: _extract_json_object
# Args:
#   raw_text (str): LLM raw text response.
# Returns:
#   dict[str, Any] | None: Parsed JSON object if found.
# Description:
#   Extracts the first JSON object from arbitrary text.
def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    matched = re.search(r"\{[\s\S]*\}", raw_text)
    if not matched:
        return None

    try:
        data = json.loads(matched.group(0))
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None
    return data


# Function: _normalize_text
# Args:
#   text (str): Source text to normalize.
# Returns:
#   str: Normalized text with punctuation and whitespace removed.
# Description:
#   Applies text normalization before similarity scoring.
def _normalize_text(text: str) -> str:
    return re.sub(r"[\s，。！？；：、“”‘’《》【】（）()、,!?;:\-_'\".]+", "", text).lower()


# Function: _to_pinyin_text
# Args:
#   text (str): Chinese text.
# Returns:
#   str: Concatenated pinyin text, empty when pypinyin is unavailable.
# Description:
#   Converts Chinese characters to pinyin to support homophone tolerance.
def _to_pinyin_text(text: str) -> str:
    style_class, pinyin_function = _load_pypinyin_dependencies()
    if style_class is None or pinyin_function is None:
        return ""
    parts = pinyin_function(text, style=style_class.NORMAL, errors="ignore")
    return "".join(part[0] for part in parts if part)


# Function: _truncate_fragment
# Args:
#   text (str): Fragment text.
#   max_len (int): Maximum display length.
# Returns:
#   str: Truncated display fragment.
# Description:
#   Keeps error list concise and terminal-friendly.
def _truncate_fragment(text: str, max_len: int = 16) -> str:
    if len(text) <= max_len:
        return text
    return f"{text[:max_len]}..."


# Function: _build_error_list
# Args:
#   standard_norm (str): Normalized standard text.
#   transcript_norm (str): Normalized transcript text.
#   max_items (int): Maximum number of diff items to return.
# Returns:
#   list[str]: Human-readable mismatch list.
# Description:
#   Builds mismatch summaries based on sequence alignment operations.
def _build_error_list(
    standard_norm: str,
    transcript_norm: str,
    max_items: int = 6,
) -> list[str]:
    if not standard_norm or not transcript_norm:
        return ["Input too short to generate detailed mismatch list."]

    matcher = SequenceMatcher(None, standard_norm, transcript_norm)
    errors: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        expected = _truncate_fragment(standard_norm[i1:i2])
        actual = _truncate_fragment(transcript_norm[j1:j2])

        if tag == "replace":
            errors.append(f"替换错误：期望 '{expected}'，实际为 '{actual}'。")
        elif tag == "delete":
            errors.append(f"漏读内容：'{expected}'。")
        elif tag == "insert":
            errors.append(f"多读内容：'{actual}'。")

        if len(errors) >= max_items:
            break

    return errors or ["未发现明显的字符级错误。"]


# Function: _coerce_bool
# Args:
#   value (Any): Raw boolean-like value.
#   fallback (bool): Fallback value when coercion fails.
# Returns:
#   bool: Parsed boolean value.
# Description:
#   Converts strings and numbers into booleans safely.
def _coerce_bool(value: Any, fallback: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "y", "pass", "passed"}:
            return True
        if text in {"false", "0", "no", "n", "fail", "failed"}:
            return False
    return fallback


# Function: _coerce_score
# Args:
#   value (Any): Raw score-like value.
#   fallback (float): Fallback score.
# Returns:
#   float: Score clamped to [0, 100].
# Description:
#   Converts score field into a validated numeric score.
def _coerce_score(value: Any, fallback: float) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = fallback
    return max(0.0, min(100.0, score))


# Function: evaluate_recitation_with_llm
# Args:
#   poem_name (str): Poem name.
#   standard_text (str): Standard poem text.
#   transcript (str): ASR or fallback transcript.
# Returns:
#   dict[str, Any] | None: Structured evaluation result, or None on failure.
# Description:
#   Uses text LLM for recitation grading and parses strict JSON output.
def evaluate_recitation_with_llm(
    poem_name: str,
    standard_text: str,
    transcript: str,
) -> dict[str, Any] | None:
    try:
        client = LLMClient.from_config()
    except (FileNotFoundError, RuntimeError, ValueError, OSError):
        return None

    user_prompt = (
        f"poem_name: {poem_name}\n"
        f"standard_text: {standard_text}\n"
        f"student_transcript: {transcript}\n\n"
        "请仅输出 JSON 格式结果。"
    )

    try:
        raw_reply = client.chat(
            user_message=user_prompt,
            system_message=VOICE_EVALUATION_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=380,
        )
    except (RuntimeError, ValueError, TypeError, OSError, ConnectionError, TimeoutError):
        return None

    data = _extract_json_object(raw_reply)
    if data is None:
        return None

    score = _coerce_score(data.get("score"), fallback=0.0)
    passed = _coerce_bool(data.get("pass"), fallback=score >= 78.0)

    raw_errors = data.get("error_list", [])
    if isinstance(raw_errors, list):
        error_list = [str(item).strip() for item in raw_errors if str(item).strip()][:6]
    else:
        error_text = str(raw_errors).strip()
        error_list = [error_text] if error_text else []

    suggestion = str(data.get("suggestion", "")).strip()
    if not suggestion:
        suggestion = "请再练习一遍，重点关注出错的部分。"

    if not error_list and not passed:
        error_list = _build_error_list(_normalize_text(standard_text), _normalize_text(transcript))

    return {
        "pass": passed,
        "score": score,
        "error_list": error_list,
        "suggestion": suggestion,
        "source": "llm",
    }


# Function: evaluate_recitation_with_rules
# Args:
#   standard_text (str): Standard poem text.
#   transcript (str): ASR or fallback transcript.
# Returns:
#   dict[str, Any]: Rule-based evaluation result.
# Description:
#   Provides deterministic fallback scoring when LLM evaluation is unavailable.
def evaluate_recitation_with_rules(standard_text: str, transcript: str) -> dict[str, Any]:
    standard_norm = _normalize_text(standard_text)
    transcript_norm = _normalize_text(transcript)

    if not standard_norm or not transcript_norm:
        return {
            "pass": False,
            "score": 0.0,
            "error_list": ["转录文本或标准文本为空。"],
            "suggestion": "请口齿清晰地朗读，或切换到手动输入模式。",
            "source": "rules",
        }

    char_ratio = SequenceMatcher(None, transcript_norm, standard_norm).ratio()

    pinyin_ratio = 0.0
    standard_pinyin = _to_pinyin_text(standard_norm)
    transcript_pinyin = _to_pinyin_text(transcript_norm)
    if standard_pinyin and transcript_pinyin:
        pinyin_ratio = SequenceMatcher(None, transcript_pinyin, standard_pinyin).ratio()

    score = round(max(char_ratio, pinyin_ratio) * 100.0, 1)
    passed = score >= 78.0

    error_list = _build_error_list(standard_norm, transcript_norm)

    if score >= 90:
        suggestion = "背诵很棒！请保持节奏和发音的稳定。"
    elif score >= 78:
        suggestion = "背诵通过。请复习出错的句子以提升流畅度。"
    else:
        suggestion = "建议先逐句练习，再连贯背诵整首诗。"

    return {
        "pass": passed,
        "score": score,
        "error_list": error_list,
        "suggestion": suggestion,
        "source": "rules",
    }


# Function: _build_result
# Args:
#   transcript (str): Final transcript used for grading.
#   evaluation_data (dict[str, Any]): Structured grading output.
#   audio_path (Path): Stored audio path.
#   transcript_path (Path): Stored transcript path.
# Returns:
#   VoiceRecitationResult: Final typed result object.
# Description:
#   Converts loose evaluation dict into a normalized dataclass result.
def _build_result(
    transcript: str,
    evaluation_data: dict[str, Any],
    audio_path: Path,
    transcript_path: Path,
) -> VoiceRecitationResult:
    raw_error_list = evaluation_data.get("error_list", [])
    if isinstance(raw_error_list, list):
        parsed_errors = [str(item).strip() for item in raw_error_list if str(item).strip()][:6]
    else:
        parsed_errors = [str(raw_error_list).strip()] if str(raw_error_list).strip() else []

    return VoiceRecitationResult(
        transcript=transcript,
        passed=bool(evaluation_data.get("pass", False)),
        score=_coerce_score(evaluation_data.get("score"), fallback=0.0),
        error_list=parsed_errors,
        suggestion=str(evaluation_data.get("suggestion", "")).strip(),
        source=str(evaluation_data.get("source", "rules")).strip() or "rules",
        audio_path=str(audio_path),
        transcript_path=str(transcript_path),
    )


# Function: run_voice_recitation_workflow
# Args:
#   poem_name (str): Current poem name.
#   standard_text (str): Standard poem text for grading.
# Returns:
#   VoiceRecitationResult | None: Result object; None when user cancels or no valid input.
# Description:
#   Executes end-to-end voice pipeline: record -> ASR -> save transcript -> LLM grading.
def run_voice_recitation_workflow(
    poem_name: str,
    standard_text: str,
) -> VoiceRecitationResult | None:
    if not standard_text.strip():
        print("该诗歌没有可用的标准文本。")
        return None

    start_input = input("\n[语音背诵] 按回车开始（输入 q 取消）：").strip().lower()
    if start_input in QUIT_WORDS:
        return None

    audio_path, transcript_path = build_voice_artifact_paths(poem_name)
    transcript = ""

    try:
        record_audio_to_wav(audio_path=audio_path)
        print(f"音频已保存：{audio_path}")
    except (RuntimeError, ValueError, OSError) as exc:
        _append_error_log("record", exc)
        print(f"录音失败：{exc}")
        print("已切换到手动输入模式。")
        transcript = input("请输入您的背诵内容（输入 q 取消）：").strip()
        if transcript.lower() in QUIT_WORDS or not transcript:
            return None

    if not transcript:
        asr_error: Exception | None = None
        for attempt in range(1, 3):
            try:
                transcript = transcribe_audio_file(audio_path)
                break
            except (RuntimeError, ValueError, OSError, ConnectionError, TimeoutError) as exc:
                asr_error = exc
                _append_error_log(f"asr_attempt_{attempt}", exc)
                if attempt == 1:
                    print("ASR 识别失败，正在重试...")

        if not transcript:
            if asr_error is not None:
                print(f"ASR 识别失败：{asr_error}")
            print("已切换到手动输入模式，请检查麦克风权限或网络连接。")
            transcript = input("请输入您的背诵内容（输入 q 取消）：").strip()
            if transcript.lower() in QUIT_WORDS or not transcript:
                return None

    try:
        save_transcript_text(transcript_path=transcript_path, transcript=transcript)
    except OSError as exc:
        _append_error_log("save_transcript", exc)

    llm_eval = evaluate_recitation_with_llm(
        poem_name=poem_name,
        standard_text=standard_text,
        transcript=transcript,
    )
    evaluation = llm_eval if llm_eval is not None else evaluate_recitation_with_rules(
        standard_text=standard_text,
        transcript=transcript,
    )

    return _build_result(
        transcript=transcript,
        evaluation_data=evaluation,
        audio_path=audio_path,
        transcript_path=transcript_path,
    )
