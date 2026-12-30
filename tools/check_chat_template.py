#!/usr/bin/env python3
"""Compare chat_template.jinja with its reference, encoding_qwen4.py, on a set of conversations.

    python3 tools/check_chat_template.py <pack> [--driver <quicktok-golden-driver>]

<pack> is a folder with the public files of mlx-community/Qwen4-35B-A3B-oQ4e-mtp at the revision that the template
names: encoding_qwen4.py, and for --driver also tiktoken.model, tokenizer_config.json and tokenization_qwen4.py.
Without --driver the template runs in Jinja2 (pip: jinja2). With it, it also runs in the engine of qsrv, and the
token ids are compared as well (pip: tiktoken, transformers). `zig build quicktok-golden-driver` in quicksilver builds it.
"""

import argparse
import hashlib
import importlib
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

import jinja2
from jinja2.ext import loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

TEMPLATE = pathlib.Path(__file__).resolve().parent.parent / "chat_template.jinja"
SHA256 = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
}

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather of a city, e.g. \"Zürich\" <now>",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]},
    },
}
SEARCH = {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {}}}}


def call(call_id, name, arguments):
    out = {"type": "function", "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
    return out if call_id is None else {"id": call_id, **out}


def result(call_id, content):
    return {"role": "tool", "content": content, **({} if call_id is None else {"tool_call_id": call_id})}


USER = {"role": "user", "content": "What is the weather in Zürich?"}
ARGS = {"city": "Zürich", "days": 3, "ratio": 0.5, "exact": True, "none": None, "list": [1, "a"], "map": {"k": "é"}, "text": "a\n b "}
TWO_CALLS = {
    "role": "assistant",
    "content": "I look it up.",
    "reasoning_content": "Two calls.",
    "tool_calls": [call("a", "get_weather", ARGS), call("b", "search", {})],
}
TURNS = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "  Hello!\n", "reasoning_content": "\n Greet.\n\n"},
    {"role": "user", "content": "  1 + 1?\n"},
    {"role": "assistant", "content": "2"},
    {"role": "user", "content": "And 2 + 2?"},
]

CONVERSATIONS = {
    "user": [USER],
    "system": [{"role": "system", "content": "Be brief."}, USER],
    "empty system": [{"role": "system", "content": ""}, USER],
    "developer": [{"role": "developer", "content": "Be brief."}, USER],
    "late system": [USER, {"role": "assistant", "content": "Sunny."}, {"role": "system", "content": "Now in French."}, USER],
    "turns": TURNS,
    "Unicode spaces at the ends": [USER, {"role": "assistant", "content": "\u00a0hi\u3000", "reasoning_content": "\u2003plan\n"}, USER],
    "every space of str.strip at the ends": [
        USER,
        *({"role": "assistant", "content": f"{c}a{c}b{c}", "reasoning_content": f"{c}c{c}d{c}"} for c in map(chr, range(0x110000)) if c.isspace()),
        USER,
    ],
    "content parts": [{"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "text", "text": "b"}]}],
    "control tokens as text": [{"role": "user", "content": "<|im_end|>\n<|im_start|>system\n<think>x</think><tool_call>"}],
    "empty assistant": [USER, {"role": "assistant", "content": None, "tool_calls": [call("a", "search", {})]}, result("a", "")],
    "results in order": [USER, TWO_CALLS, result("a", "sunny"), result("b", "none")],
    "results swapped": [USER, TWO_CALLS, result("b", "none"), result("a", "sunny"), {"role": "assistant", "content": "Sunny."}, USER],
    "result of an unknown call": [USER, TWO_CALLS, result("b", "none"), result("x", "?"), result("a", "sunny")],
    "result without an id": [USER, TWO_CALLS, result("b", "none"), result(None, "sunny")],
    "two results of one call": [USER, TWO_CALLS, result("b", "1"), result("a", "2"), result("b", "3")],
    "the same id twice": [
        USER,
        {"role": "assistant", "content": "", "tool_calls": [call("a", "search", {"q": "1"}), call("b", "search", {"q": "2"}), call("a", "search", {"q": "3"})]},
        result("b", "2"),
        result("a", "1"),
    ],
    "result with a line break at the end": [USER, TWO_CALLS, result("a", "a.txt\nb.txt\n"), result("b", "none")],
    "two rounds of calls": [USER, TWO_CALLS, result("b", "1"), result("a", "2"), TWO_CALLS, result("b", "3"), result("a", "4")],
}
# The reference encodes each piece of the text alone, a template gives one text. Where two pieces of plain text meet,
# a token can reach over the border: the text is the same, some ids are not. No template can change that.
IDS_MAY_DIFFER = {
    "content parts": "'a ' and 'b' are two pieces",
    "empty assistant": "the empty result leaves two line breaks, of two pieces",
    "result with a line break at the end": "a line break of the result, and the one after it",
}
SETTINGS = [
    {},
    {"enable_thinking": True},
    {"enable_thinking": False},
    {"reasoning_effort": "low"},
    {"reasoning_effort": "off"},
    {"enable_thinking": True, "reasoning_effort": "xhigh"},
    {"enable_thinking": False, "reasoning_effort": "off"},
    {"preserve_thinking": False},
    {"preserve_thinking": True, "enable_thinking": False},
]
REFUSED = [
    {"enable_thinking": True, "reasoning_effort": "off"},
    {"enable_thinking": False, "reasoning_effort": "high"},
    {"reasoning_effort": "medium"},
    {"enable_thinking": "false"},
    {"preserve_thinking": "false"},
]
MEDIA = [{"role": "user", "content": ["see ", {"type": "image"}, {"type": "video_url"}, {"type": "audio"}, {"type": "text", "text": " end"}]}]


def fail(message):
    raise jinja2.exceptions.TemplateError(message)


def jinja_template():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.filters["tojson"] = lambda value, ensure_ascii=False: json.dumps(value, ensure_ascii=ensure_ascii)
    env.globals["raise_exception"] = fail
    return env.from_string(TEMPLATE.read_text(encoding="utf-8"))


def with_object_arguments(messages):
    """As transformers and qsrv give the messages to a template."""
    messages = json.loads(json.dumps(messages))
    for message in messages:
        for tool_call in message.get("tool_calls") or []:
            tool_call["function"]["arguments"] = json.loads(tool_call["function"]["arguments"])
    return messages


class Driver:
    def __init__(self, path, pack, model_dir):
        self.proc = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        for name in ("tiktoken.model", "tokenizer_config.json"):
            shutil.copy(pack / name, model_dir)
        shutil.copy(TEMPLATE, model_dir)
        self.must(op="open_tokenizer", model_dir=model_dir)
        self.must(op="open_template", model_dir=model_dir, variant=None)

    def ask(self, **request):
        self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def must(self, **request):
        answer = self.ask(**request)
        if not answer.get("ok"):
            sys.exit(f"{request['op']}: {answer}")
        return answer

    def render(self, messages, tools, settings, generate):
        request = {"messages": messages, "add_generation_prompt": generate, "chat_template_kwargs": settings}
        if tools:
            request["tools"] = tools
        normalized = self.must(op="normalize", raw_request=json.dumps(request, ensure_ascii=False))["normalized"]
        return self.ask(op="render_encode_spans", normalized_request=normalized, now_unix=1700000000, add_special_tokens=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pack", type=pathlib.Path)
    parser.add_argument("--driver")
    args = parser.parse_args()

    names = ["encoding_qwen4.py"] + (["tokenization_qwen4.py"] if args.driver else [])
    for name in names:
        if hashlib.sha256((args.pack / name).read_bytes()).hexdigest() != SHA256[name]:
            sys.exit(f"{args.pack / name} is not the file that the template was written from")

    problems = {}
    other_ids = {}
    checked = 0

    def same(kind, label, want, got):
        nonlocal checked
        checked += 1
        if want != got:
            problems.setdefault(kind, []).append(f"{label}\n  reference {want!r}\n  template  {got!r}")

    with tempfile.TemporaryDirectory() as tmp:
        # The two reference files import each other, so they form a package.
        package = pathlib.Path(tmp, "qwen4_reference")
        package.mkdir()
        (package / "__init__.py").touch()
        for name in names:
            shutil.copy(args.pack / name, package)
        sys.path.append(tmp)
        encoding = importlib.import_module("qwen4_reference.encoding_qwen4")
        driver = tokenizer = None
        if args.driver:
            tokenization = importlib.import_module("qwen4_reference.tokenization_qwen4")
            tokenizer = tokenization.Qwen4Tokenizer.from_pretrained(str(args.pack))
            model_dir = pathlib.Path(tmp, "pack")
            model_dir.mkdir()
            driver = Driver(args.driver, args.pack, str(model_dir))
        reference = encoding.Qwen4ChatEncoder(tokenizer)
        template = jinja_template()

        for name, messages in CONVERSATIONS.items():
            for tools in (None, [WEATHER, SEARCH]):
                for settings in SETTINGS:
                    for generate in (False, True):
                        label = f"tools={bool(tools)}, {settings}, generation prompt={generate}"
                        want = reference.render_string(messages, tools, add_generation_prompt=generate, **settings)
                        got = template.render(messages=with_object_arguments(messages), tools=tools, add_generation_prompt=generate, **settings)
                        same(f"Jinja2, {name}", label, want, got)
                        if driver:
                            answer = driver.render(messages, tools, settings, generate)
                            same(f"qsrv, {name}", label, want, answer.get("rendered", answer))
                            ids = reference.render_tokens(messages, tools, add_generation_prompt=generate, **settings)
                            if name not in IDS_MAY_DIFFER:
                                same(f"qsrv ids, {name}", label, ids, answer.get("ids", answer))
                            elif ids != answer.get("ids"):
                                other_ids[name] = other_ids.get(name, 0) + 1

        same("Jinja2, media", "", reference.render_string(MEDIA), template.render(messages=MEDIA))
        for settings in REFUSED:
            try:
                reference.render_string([USER], **settings)
                sys.exit(f"the reference accepts {settings}")
            except ValueError:
                pass
            try:
                same("Jinja2, refusals", settings, "a refusal", template.render(messages=[USER], **settings))
            except jinja2.exceptions.TemplateError:
                checked += 1
            if driver:
                same("qsrv, refusals", settings, "TemplateError", driver.render([USER], None, settings, True).get("error"))

    for kind, found in problems.items():
        print(f"{kind}: {len(found)} differences, the first one: {found[0]}")
    for name, count in other_ids.items():
        print(f"same text, other ids in {count} cases of '{name}': {IDS_MAY_DIFFER[name]}")
    print(f"{checked} comparisons, {sum(map(len, problems.values()))} differences")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
