"""Offline request and response codec for the two proposed Full planners."""

from copy import deepcopy
import json

MODELS = {"qwen": "qwen3.8-flash", "deepseek": "deepseek-flash"}
REASONING = {"qwen": "medium", "deepseek": "high"}
DEEPSEEK_BODY_LIMIT = 48 * 2**20
DEEPSEEK_REFERENCED_IMAGE_LIMIT = 200 * 2**20
DEEPSEEK_TOOL_INSTRUCTIONS = (
    "Use the API's native function calls for every planning response. "
    "Do not substitute prose or a JSON message for a tool call. "
    "Choose evidence tools as needed. When the plan is ready, call commit_plan by itself."
)
DEEPSEEK_CONTINUE_AFTER_TOOL = {
    "role": "user", "content": [{"type": "input_text", "text": (
        "The host tool results above are ready. Continue the same planning turn immediately. "
        "Choose the next available native function using the returned evidence. "
        "When the plan is ready, call commit_plan alone with its full arguments."
    )}],
}


class NoNativeToolCall(ValueError):
    """A completed, identified response without a native function call."""


def deepseek_body_size(wire):
    size = len(json.dumps(wire, ensure_ascii=False).encode())
    if size > DEEPSEEK_BODY_LIMIT:
        raise ValueError("DeepSeek payload would exceed its documented request limits")
    return size


def parts(values, locate, dialect):
    output = []
    for row in values:
        if set(row) == {"text"}:
            output.append({"type": "input_text", "text": row["text"]})
        elif set(row) == {"archive_image"}:
            image = locate(row["archive_image"])
            key = "image_url" if dialect == "qwen" else "file_id"
            if set(image) != {key}:
                raise ValueError(f"{dialect} image reference must supply {key}")
            output.append({"type": "input_image", **image})
        else:
            raise ValueError("Unsupported part in the Full tool transcript")
    return output


def new_input(messages, locate, provider):
    items = []
    for message in messages:
        if message["role"] != "user":
            raise ValueError("Use the provider's recorded output for historical model turns")
        pending = []
        for part in message["parts"]:
            if "functionResponse" not in part:
                pending.extend(parts([part], locate, provider))
                continue
            if pending:
                items.append({"role": "user", "content": pending})
                pending = []
            response = part["functionResponse"]
            text = {"text": json.dumps(response["response"], ensure_ascii=False)}
            items.append({"type": "function_call_output", "call_id": response["id"],
                          "output": parts([text, *response.get("parts", [])], locate, provider)})
        if pending:
            items.append({"role": "user", "content": pending})
    if provider == "deepseek" and items and items[-1].get("type") == "function_call_output":
        items.append(deepcopy(DEEPSEEK_CONTINUE_AFTER_TOOL))
    return items


def body(provider, system, declarations, delta, locate, *, previous_id=None, history=(),
         output_tokens=32768, referenced_image_bytes=0):
    if (provider == "qwen" and history) or (provider == "deepseek" and previous_id):
        raise ValueError("Context transport differs by provider")
    wire = {
        "model": MODELS[provider], "instructions": system,
        "input": [*deepcopy(history), *new_input(delta, locate, provider)],
        "tools": [{"type": "function", **tool} for tool in declarations],
        "tool_choice": "required" if provider == "qwen" and len(declarations) == 1 else "auto",
        "max_output_tokens": output_tokens, "reasoning": {"effort": REASONING[provider]},
    }
    if provider == "qwen":
        wire["store"] = True
        if previous_id is not None:
            wire["previous_response_id"] = previous_id
    else:
        if referenced_image_bytes > DEEPSEEK_REFERENCED_IMAGE_LIMIT:
            raise ValueError("DeepSeek payload would exceed its documented request limits")
        wire["instructions"] += "\n\n" + DEEPSEEK_TOOL_INSTRUCTIONS
        deepseek_body_size(wire)
    return wire


def parse(reply, available):
    if reply.get("status") != "completed":
        raise ValueError("Incomplete Responses tool turn")
    if not reply.get("id") or (reply.get("error") is not None):
        raise ValueError("Responses tool turn lacks a usable receipt")
    calls = []
    replay = deepcopy(reply["output"])
    argument_repairs = []
    for item in replay:
        if item["type"] != "function_call":
            continue
        call_id, name = item["call_id"], item["name"]
        encoded = item["arguments"]
        try:
            args = json.loads(encoded)
        except json.JSONDecodeError as error:
            # Both LT05 providers supplied a complete plan object followed by one
            # unmatched brace. Recover the exact object without editing its fields.
            if (name != "commit_plan" or error.msg != "Extra data" or
                    encoded[error.pos:].strip() != "}"):
                raise
            item["arguments"] = encoded[:error.pos].rstrip()
            args = json.loads(item["arguments"])
            argument_repairs.append({"call_id": call_id, "tool": name,
                                     "repair": "remove_one_trailing_closing_brace"})
        if not call_id or name not in available or type(args) is not dict:
            raise ValueError("Invalid Full tool response")
        calls.append({"functionCall": {"id": call_id, "name": name, "args": args}})
    if not calls:
        raise NoNativeToolCall("A completed Full response did not contain a native function call")
    if len({x["functionCall"]["id"] for x in calls}) != len(calls):
        raise ValueError("A Full tool turn requires distinct native tool calls")
    return {"content": {"role": "model", "parts": calls},
            "id": reply["id"], "raw_output": replay,
            "model": reply.get("model"), "usage": deepcopy(reply.get("usage", {})),
            "argument_repairs": argument_repairs}


def deepseek_tool_turn(wire, send, record):
    """Use native tools in high thinking mode, with one confirmed text-only correction."""
    if wire["reasoning"]["effort"] != "high" or wire["tool_choice"] != "auto":
        raise ValueError("DeepSeek Full requires high thinking and automatic tool selection")
    names = {tool["name"] for tool in wire["tools"]}
    deepseek_body_size(wire)
    first = send(wire)
    record(first)
    try:
        return parse(first, names), first, []
    except NoNativeToolCall:
        correction = {"role": "user", "content": [{
            "type": "input_text", "text": (
                "The preceding response contained no native tool call, so the planning state did not advance. "
                "Continue the same task with the evidence and tool results already supplied. "
                "Output an actual native function call using an available tool. "
                "If ready to finish, call commit_plan alone with its complete arguments."
            )}]}
        bridge = [*deepcopy(first["output"]), correction]
        repaired = {**wire, "input": [*wire["input"], *bridge]}
        deepseek_body_size(repaired)
        second = send(repaired)
        record(second)
        return parse(second, names), second, bridge
