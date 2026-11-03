"""Owned TLS peer for a real OpenAI root -> Claude OAuth native child journey."""

import json
import shlex

from tests.fixtures import provider_legacy_peer as legacy

ACCESS, REFRESH, PASSPHRASE, USAGE = (
    legacy.ACCESS,
    legacy.REFRESH,
    legacy.PASSPHRASE,
    legacy.USAGE,
)
ROOT = "root/intake"
CHILD = ROOT + "/ask_worker/worker"
PROOF = "provider-native-workspace-proof"
OPENAI_KEY = "synthetic-native-root-key"
ROOT_USAGE = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def prepare(server, home):
    base = legacy.prepare(server, home)
    server.provider_native = {"home": home, "issued": set(), "completed": set()}
    return base


def stage_of(messages):
    for message in reversed(messages):
        if message["role"] != "user":
            continue
        content = message["content"]
        text = (
            content
            if isinstance(content, str)
            else " ".join(block.get("text", "") for block in content if block.get("type") == "text")
        )
        for stage in ("BOUND", "PENDING", "RESTORED"):
            if "KODER_PROVIDER_NATIVE_" + stage in text:
                return stage
    raise ValueError("Native provider request lacks its authorized stage")


def command(stage):
    code = 'import json,os; from pathlib import Path; p=Path("artifact.txt"); '
    if stage == "BOUND":
        code += f"p.write_text({PROOF!r}); "
    code += 'print(json.dumps({"proof":p.read_text(),"uid":os.getuid(),"env":dict(os.environ)}))'
    return "python3 -c " + shlex.quote(code)


def root_call(stage):
    return {
        "id": "call_native_provider_" + stage.lower(),
        "type": "function",
        "function": {
            "name": "ask_worker",
            "arguments": json.dumps(
                {"input": "Use your workspace. KODER_PROVIDER_NATIVE_" + stage}
            ),
        },
    }


def root_plan(body):
    if not body.get("tools"):
        return "auxiliary", "Native provider auxiliary"
    if not any(tool.get("function", {}).get("name") == "ask_worker" for tool in body["tools"]):
        raise ValueError("Native root did not advertise Agent.as_tool")
    stage = stage_of(body["messages"])
    call = root_call(stage)
    results = [
        message
        for message in body["messages"]
        if message["role"] == "tool" and message.get("tool_call_id") == call["id"]
    ]
    if not results:
        return stage, call
    (result,) = results
    calls = [
        item
        for message in body["messages"]
        if message["role"] == "assistant"
        for item in message.get("tool_calls", [])
        if item.get("id") == call["id"]
    ]
    if calls != [call]:
        raise ValueError("Native root result lacks its exact issued call")
    if stage == "PENDING":
        expected = {
            f"Native agent failed ({kind}); unfinished calls have no observed result."
            for kind in (
                "OAuthVaultRequiredError",
                "OAuthConsumerDeniedError",
                "OAuthBindingRequiredError",
            )
        }
        if result["content"] not in expected:
            raise ValueError("Native child did not report its missing authorization")
        return stage, "Native provider child pending verified"
    if result["content"] != "Native provider child " + stage.lower() + " verified":
        raise ValueError("Native root did not receive the actual child result")
    return stage, "Native provider graph " + stage.lower() + " verified"


def child_plan(body):
    if not body.get("tools"):
        return "auxiliary", "Native provider auxiliary"
    stage = stage_of(body["messages"])
    if stage == "PENDING":
        raise ValueError("Unbound native child reached the Provider")
    (tool,) = [tool for tool in body["tools"] if tool["name"] in {"exec_command", "ExecCommand"}]
    call = {
        "type": "tool_use",
        "id": "toolu_native_provider_" + stage.lower(),
        "name": tool["name"],
        "input": {"cmd": command(stage)},
    }
    results = [
        block
        for message in body["messages"]
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_result" and block.get("tool_use_id") == call["id"]
    ]
    if not results:
        return stage, call
    (result,) = results
    calls = [
        block
        for message in body["messages"]
        if message["role"] == "assistant" and isinstance(message["content"], list)
        for block in message["content"]
        if block.get("type") == "tool_use" and block.get("id") == call["id"]
    ]
    if calls != [call] or result.get("is_error"):
        raise ValueError("Native child result lacks its exact issued workspace call")
    value = json.loads(result["content"])
    observation = json.loads(value["output"])
    if value["exit_code"] != 0 or observation["proof"] != PROOF:
        raise ValueError("Native child workspace proof is incorrect")
    if not isinstance(observation["uid"], int) or not isinstance(observation["env"], dict):
        raise ValueError("Native child did not report its actual execution environment")
    return stage, "Native provider child " + stage.lower() + " verified"


def handle(handler):
    try:
        length = int(handler.headers.get("content-length") or 0)
        if not 0 < length <= 1024 * 1024:
            raise ValueError("Unexpected native Provider fixture request")
        body = json.loads(handler.rfile.read(length))
        if ACCESS in json.dumps(body) or REFRESH in json.dumps(body):
            raise ValueError("Provider credential appeared in a model payload")
        child = handler.path == "/v1/messages"
        if not child and handler.path != "/v1/chat/completions":
            raise ValueError("Unexpected native Provider endpoint")
        if handler.headers.get("Authorization") != "Bearer " + (ACCESS if child else OPENAI_KEY):
            raise ValueError("Native Provider request did not use its selected credential")
        if child and handler.headers.get("anthropic-version") != "2023-06-01":
            raise ValueError("Native Anthropic headers missing")
        stage, response = (child_plan if child else root_plan)(body)
        journey = handler.server.provider_native
        if not (journey["home"] / ".koder/tokens/.claude.vault.json").exists():
            raise ValueError("Native model request preceded Provider migration")
        node = "child" if child else "root"
        key = node, stage
        tool = isinstance(response, dict)
        if stage != "auxiliary":
            if tool:
                if key in journey["issued"]:
                    raise ValueError("Native Provider tool was replayed")
                journey["issued"].add(key)
            else:
                if key not in journey["issued"] or key in journey["completed"]:
                    raise ValueError("Native Provider result was not issued or was replayed")
                journey["completed"].add(key)
        handler._write_eight_event(
            "provider-native-model",
            node=node,
            stage=stage,
            body=body,
            host_credential_matched=True,
            tls=handler.connection.version(),
        )
        if not child:
            if not body.get("stream"):
                if stage != "auxiliary":
                    raise ValueError("Native root requires a real SDK stream")
                handler._send_json(handler._chat_completion(body, response))
                return
            delta = {"tool_calls": [{"index": 0, **response}]} if tool else {"content": response}
            handler._send_sse(
                [
                    handler._stream_chunk(body, {"role": "assistant"}),
                    handler._stream_chunk(body, delta),
                    handler._stream_chunk(body, {}, "tool_calls" if tool else "stop"),
                    {**handler._stream_chunk(body, {}), "choices": [], "usage": ROOT_USAGE},
                ]
            )
        else:
            message = {
                "id": "msg_native_provider_fixture",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [],
                "usage": USAGE,
            }
            if not body.get("stream"):
                handler._send_json(
                    {
                        **message,
                        "content": [response] if tool else [{"type": "text", "text": response}],
                        "stop_reason": "tool_use" if tool else "end_turn",
                    }
                )
                handler._write_eight_event(
                    "provider-native-response-complete",
                    node=node,
                    stage=stage,
                    result=not tool,
                    stream=False,
                    usage=USAGE,
                )
                return
            block = {**response, "input": {}} if tool else {"type": "text", "text": ""}
            delta = (
                {"type": "input_json_delta", "partial_json": json.dumps(response["input"])}
                if tool
                else {"type": "text_delta", "text": response}
            )
            handler._send_sse(
                [
                    {
                        "type": "message_start",
                        "message": {**message, "usage": {**USAGE, "output_tokens": 0}},
                    },
                    {"type": "content_block_start", "index": 0, "content_block": block},
                    {"type": "content_block_delta", "index": 0, "delta": delta},
                    {"type": "content_block_stop", "index": 0},
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use" if tool else "end_turn"},
                        "usage": {"output_tokens": USAGE["output_tokens"]},
                    },
                    {"type": "message_stop"},
                ]
            )
        handler._write_eight_event(
            "provider-native-response-complete",
            node=node,
            stage=stage,
            result=not tool,
            stream=True,
            usage=USAGE if child else ROOT_USAGE,
        )
    except (ValueError, TypeError, KeyError) as error:
        handler._write_eight_event("provider-native-rejected", reason=str(error))
        handler._send_error(str(error))
