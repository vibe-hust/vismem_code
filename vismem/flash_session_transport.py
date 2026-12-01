"""Responses API transports used for the planner comparisons."""

import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import BoundedSemaphore
import json
from time import time

import requests

import os
from pathlib import Path
from .responses_wire import MODELS, body, deepseek_tool_turn, new_input, parse
from .session_interactions import delta_contents
from .session_memory import PREFIX
from .session_transport import VLMRequestError


DEEPSEEK_BASE = "https://api.deepseek.com"
QWEN_BODY_LIMIT = 64_000_000
FILE_TTL_SECONDS = 24 * 3600
DEEPSEEK_INFERENCE_SLOTS = BoundedSemaphore(8)


def bridge_config(provider):
    return {"provider": provider, "model": MODELS[provider], "timeout": 900,
            "max_output_tokens": 32768,
            "transport": "responses-previous-id" if provider == "qwen" else "responses-file-replay"}


def image_ids(items):
    for item in items:
        if isinstance(item, list):
            yield from image_ids(item)
        elif isinstance(item, dict):
            if item.get("type") == "input_image":
                yield item.get("file_id")
            else:
                yield from image_ids(list(item.values()))


class FlashFullBackend:
    def __init__(self, provider, key):
        self.config = bridge_config(provider)
        self.provider, self.model = provider, MODELS[provider]
        self.base = os.environ["VISMEM_QWEN_BASE_URL"].rstrip("/") if provider == "qwen" else DEEPSEEK_BASE
        if not self.base.startswith("https://"):
            raise ValueError("The planner endpoint must use HTTPS")
        self.key = key

    def post(self, endpoint, **kwargs):
        headers = {**kwargs.pop("headers", {}), "Authorization": "Bearer " + self.key}
        slots = DEEPSEEK_INFERENCE_SLOTS if self.provider == "deepseek" and endpoint == "/responses" else nullcontext()
        with slots, requests.Session() as client:
            client.trust_env = False
            response = client.post(
                self.base + endpoint, headers=headers, timeout=(85, 400),
                allow_redirects=False, **kwargs,
            )
        if response.status_code != 200:
            error = VLMRequestError(self.provider, response.status_code)
            error.session_diagnostics = {"endpoint": endpoint, "http": response.status_code,
                "provider_error": response.text[:1200].replace(self.key, "[REDACTED]")}
            raise error
        return response.json()

    def upload(self, frame):
        pixels = base64.b64decode(frame["data"], validate=True)
        result = self.post(
            "/files", data={"purpose": "user_data", "expires_after[anchor]": "created_at",
                            "expires_after[seconds]": FILE_TTL_SECONDS},
            files={"file": (frame["sha256"] + ".png", pixels, "image/png")},
        )
        if not result["id"].startswith("file-api-") or result["bytes"] != len(pixels):
            raise ValueError("File receipt does not match the original frame")
        return {"file_id": result["id"], "bytes": result["bytes"],
                "expires_at": result.get("expires_at") or time() + FILE_TTL_SECONDS}

    def request(self, prompt, images, schema):
        if not prompt.startswith(PREFIX) or schema:
            raise ValueError("Expected a Full planning envelope")
        envelope = json.loads(prompt[len(PREFIX):])
        if (envelope.get("api_protocol") != "interactions" or
                envelope.get("max_output_tokens") != self.config["max_output_tokens"]):
            raise ValueError("Unexpected Full planning protocol or output budget")
        state = envelope.get("interaction_state") or {}
        turns = delta_contents(envelope)
        if not turns:
            raise ValueError("Expected new planning input")
        prefix = envelope["contents"][:envelope["context_prefix_length"]]
        memory = "\n\n".join(part["text"] for message in prefix if message["role"] == "user"
                             for part in message["parts"] if "text" in part)
        instructions = envelope["system"] + "\n\nCurrent authoritative task and memory:\n" + memory
        declarations = envelope["declarations"]
        by_id = {frame["id"]: {**frame, "mime_type": "image/png",
                              "data": base64.b64encode(Path(frame["path"]).read_bytes()).decode("ascii")}
                 for frame in images}
        if any(frame["mime_type"] != "image/png" for frame in by_id.values()):
            raise ValueError("Full comparison requires original PNG frames")
        attempts = []
        if self.provider == "qwen":
            def locate(ident):
                return {"image_url": "data:image/png;base64," + by_id[ident]["data"]}

            payload = body("qwen", instructions, declarations, turns, locate,
                           previous_id=state.get("id"), output_tokens=envelope["max_output_tokens"])
            wire = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            if len(wire) > QWEN_BODY_LIMIT:
                raise ValueError("Qwen Responses request exceeds the 64 MB workspace limit")
            raw = self.post("/responses", data=wire, headers={"Content-Type": "application/json"})
            attempts.append(raw)
            parsed = self.parse_with_receipts(raw, declarations, attempts)
            extra = {}
        else:
            extra, parsed, raw = self.deepseek(envelope, state, turns, instructions,
                                              declarations, by_id, attempts)
        selected = parsed["usage"]
        prompt_tokens = selected["input_tokens"]
        output_tokens = selected["output_tokens"]
        return {"provider": self.provider, "model": self.model, "returned_model": parsed["model"],
                "complete": True, "content": parsed["content"], "raw": raw,
                "argument_repairs": parsed["argument_repairs"],
                "provider_attempts": [{"id": row.get("id"), "usage": row.get("usage"),
                    "output_types": [item["type"] for item in row.get("output", [])]} for row in attempts],
                "usage": {"promptTokenCount": prompt_tokens, "candidatesTokenCount": output_tokens,
                          "totalTokenCount": prompt_tokens + output_tokens},
                "interaction_state": {"id": parsed["id"], "window": envelope["session_window"],
                    "cursor": len(envelope["contents"]) - envelope["context_prefix_length"] + 1,
                    "retained_tokens": prompt_tokens + output_tokens, **extra}}

    def parse_with_receipts(self, raw, declarations, attempts):
        try:
            return parse(raw, {tool["name"] for tool in declarations})
        except ValueError as error:
            error.session_diagnostics = {"provider_replies": attempts}
            raise

    def deepseek(self, envelope, state, turns, instructions, declarations, by_id, attempts):
        history = state.get("replay", [])
        files = state.get("files_by_sha256", {}).copy()
        pending = {frame["sha256"]: frame for frame in by_id.values() if frame["sha256"] not in files}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for digest, record in zip(pending, pool.map(self.upload, pending.values())):
                files[digest] = record
        locate = lambda ident: {"file_id": files[by_id[ident]["sha256"]]["file_id"]}
        new = new_input(turns, locate, "deepseek")
        sizes = {record["file_id"]: record for record in files.values()}
        referenced = list(image_ids([*history, *new]))
        if any(sizes[ident]["expires_at"] < time() + 900 for ident in set(referenced)):
            raise ValueError("A retained DeepSeek image reference is expiring; reconcile the original PNG first")
        payload = body("deepseek", instructions, declarations, turns, locate, history=history,
                       output_tokens=envelope["max_output_tokens"],
                       referenced_image_bytes=sum(sizes[ident]["bytes"] for ident in referenced))
        try:
            parsed, raw, correction = deepseek_tool_turn(
                payload, lambda data: self.post("/responses", json=data), attempts.append)
        except (ValueError, VLMRequestError) as error:
            diagnostic = getattr(error, "session_diagnostics", {})
            error.session_diagnostics = {**diagnostic, "provider_replies": attempts}
            raise
        return ({"replay": [*history, *new, *correction, *parsed["raw_output"]],
                 "files_by_sha256": files}, parsed, raw)
