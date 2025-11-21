import json
import os
import time
import unicodedata
from typing import Dict, Optional

import requests

from basereal import BaseReal
from logger import logger

SENTENCE_PUNCTUATION = ",.!;:，。！？：；"


def llm_response(message: str, nerfreal: BaseReal):
    """Dispatch LLM request according to runtime options."""
    opt = getattr(nerfreal, "opt", None)
    provider = getattr(opt, "llm_provider", "dify") if opt else "dify"

    if provider == "dify":
        client = DifyChatClient(opt)
        client.stream_chat(message, nerfreal)
    else:
        logger.error("Unsupported llm provider '%s'", provider)


class DifyChatClient:
    """Minimal SSE client for local Dify Chat API."""

    def __init__(self, opt):
        self.opt = opt
        base_url = getattr(opt, "dify_base_url", "http://127.0.0.1:8000") if opt else "http://127.0.0.1:8000"
        self.base_url = base_url.rstrip("/")
        api_key = getattr(opt, "dify_api_key", None) if opt else None
        self.api_key = api_key or os.getenv("DIFY_API_KEY") or "app-uzufm6EUEIjCu67kQUIRKQaJ"
        self.user = getattr(opt, "dify_user", "speaker-1") if opt else "speaker-1"
        self.response_mode = getattr(opt, "dify_response_mode", "streaming") if opt else "streaming"
        self.timeout = getattr(opt, "dify_timeout", 300)
        self.inputs = self._parse_inputs(getattr(opt, "dify_inputs", None)) if opt else {}

    @staticmethod
    def _parse_inputs(value: Optional[str]) -> Dict:
        if not value:
            return {}
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            logger.warning("Failed to parse --dify_inputs, expect JSON dict string")
        return {}

    def stream_chat(self, query: str, nerfreal: BaseReal):
        url = f"{self.base_url}/v1/chat-messages"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "response_mode": self.response_mode,
            "conversation_id": getattr(self.opt, "dify_conversation_id", None),
            "inputs": self.inputs,
            "user": self.user,
            "files": [],
        }
        logger.info("Dify request: %s", {k: v for k, v in payload.items() if k != "inputs"})

        # Record LLM start time
        llm_start_time = time.perf_counter()
        if hasattr(nerfreal, 'timing_stats'):
            nerfreal.timing_stats['llm_start_time'] = llm_start_time
        
        start_time = time.perf_counter()
        try:
            with requests.post(
                url,
                json=payload,
                headers=headers,
                stream=True,
                timeout=(10, self.timeout),
            ) as resp:
                resp.raise_for_status()
                logger.info("Dify connected in %.3fs", time.perf_counter() - start_time)
                self._consume_stream(resp, nerfreal)
                
                # Record LLM end time
                llm_end_time = time.perf_counter()
                if hasattr(nerfreal, 'timing_stats'):
                    nerfreal.timing_stats['llm_end_time'] = llm_end_time
                    nerfreal.timing_stats['llm_time'] = llm_end_time - llm_start_time
                    logger.info("LLM response time: %.3fs", nerfreal.timing_stats['llm_time'])
        except requests.RequestException as exc:
            logger.exception("Dify request failed: %s", exc)
            # Record LLM end time even on error
            if hasattr(nerfreal, 'timing_stats'):
                nerfreal.timing_stats['llm_end_time'] = time.perf_counter()
                if nerfreal.timing_stats['llm_start_time']:
                    nerfreal.timing_stats['llm_time'] = nerfreal.timing_stats['llm_end_time'] - nerfreal.timing_stats['llm_start_time']

    def _consume_stream(self, resp: requests.Response, nerfreal: BaseReal):
        buffered_sentence = ""
        full_response_text = ""  # Collect full response for display
        first_chunk_logged = False
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.strip()
            if not line.startswith("data:"):
                continue

            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue

            try:
                payload = json.loads(data_str)
            except json.JSONDecodeError:
                logger.warning("Invalid SSE data: %s", data_str)
                continue

            event = (payload.get("event") or "").lower()

            if event in {"message", "agent_message"}:
                answer = payload.get("answer") or ""
                if not first_chunk_logged:
                    logger.info("Dify streaming chunk received (event=%s)", event)
                    first_chunk_logged = True
                logger.info("Dify chunk [%s]: %s", event, answer)
                # Collect full response text
                full_response_text += answer
                buffered_sentence = self._push_text(answer, buffered_sentence, nerfreal)

                conversation_id = payload.get("conversation_id")
                if conversation_id and self.opt is not None:
                    setattr(self.opt, "dify_conversation_id", conversation_id)
                continue

            if event in {"message_end", "agent_message_end"}:
                logger.info("Dify event %s received", event)
                # Get final answer if available
                final_answer = payload.get("answer") or ""
                if final_answer:
                    full_response_text += final_answer
                break

            if event and event not in {"agent_thought", "message_file", "tts_message", "tts_message_end"}:
                logger.info("Dify SSE event '%s': %s", event, payload)

        # Store full response text for display
        if hasattr(nerfreal, 'llm_response_text'):
            nerfreal.llm_response_text = full_response_text.strip() if full_response_text else buffered_sentence.strip()
            logger.info("LLM response text stored: %s", nerfreal.llm_response_text[:100] + "..." if len(nerfreal.llm_response_text) > 100 else nerfreal.llm_response_text)

        if buffered_sentence:
            cleaned = self._sanitize_for_tts(buffered_sentence.strip())
            if cleaned:
                nerfreal.put_msg_txt(cleaned)
            else:
                logger.debug("Skip trailing buffered sentence composed of unsupported symbols")

    def _push_text(self, text: str, buffer: str, nerfreal: BaseReal) -> str:
        if not text:
            return buffer
        buffer += text
        last_pos = 0
        for idx, ch in enumerate(buffer):
            if ch in SENTENCE_PUNCTUATION:
                sentence = buffer[last_pos : idx + 1]
                last_pos = idx + 1
                stripped = sentence.strip()
                if stripped:
                    cleaned = self._sanitize_for_tts(stripped)
                    if cleaned:
                        nerfreal.put_msg_txt(cleaned)
                    else:
                        logger.debug("Skip sentence composed of unsupported symbols: %s", stripped)
        return buffer[last_pos:]

    def _sanitize_for_tts(self, text: str) -> str:
        """Remove emoji / unsupported symbols that break CosyVoice or console logging."""
        if not text:
            return text

        cleaned_chars = []
        removed_chars = []
        for ch in text:
            code = ord(ch)
            category = unicodedata.category(ch)
            # Remove surrogate pairs, variation selectors, and emoji-like symbols.
            if category == "Cs" or code in (0x200D, 0xFE0F):
                removed_chars.append(ch)
                continue
            if category == "So" and code >= 0x2600:
                removed_chars.append(ch)
                continue
            if code >= 0x1F000:
                removed_chars.append(ch)
                continue
            cleaned_chars.append(ch)

        if removed_chars:
            logger.debug(
                "Removed unsupported characters before TTS: %s",
                "".join(removed_chars),
            )
        return "".join(cleaned_chars)