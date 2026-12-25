"""Capture exact OpenAI-compatible completion token IDs + chat smoke; Python stdlib only."""

import argparse
import concurrent.futures
import json
import threading
import urllib.request
from pathlib import Path

SHORT = [608, 4894, 304, 6918, 357]
CALC = [39, 663, 242, 40, 483]
PROMPTS = [SHORT, CALC, (SHORT + CALC) * 19 + [242]]


def token_list(value):
    if (
        not isinstance(value, list)
        or not value
        or not all(type(i) is int and i >= 0 for i in value)
    ):
        raise ValueError("expected a nonempty array of nonnegative integer token IDs")
    return value


def run(base):
    def request(route, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(
            base.rstrip("/") + route, data, {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=240) as response:
            return json.load(response)

    def complete(prompt):
        payload = dict(
            model="minicpm5",
            prompt=prompt,
            temperature=0,
            max_tokens=12,
            seed=0,
            ignore_eos=True,
            return_token_ids=True,
        )
        body = request("/v1/completions", payload)
        choice = body["choices"][0]
        ids = choice["token_ids"]
        assert len(ids) == 12 and all(type(i) is int for i in ids), body
        inp = choice["prompt_token_ids"]
        assert inp == prompt, (inp, prompt)
        return dict(
            input=prompt,
            ids=ids,
            text=choice["text"],
            usage=body["usage"],
            finish_reason=choice["finish_reason"],
        )

    models = request("/v1/models")
    assert [x["id"] for x in models["data"]] == ["minicpm5"], models
    # Fixed real checkpoint tokenizer IDs; one additional deterministic long prompt exercises mixed prefill.
    short, prompts = SHORT, PROMPTS
    serial = [complete(p) for p in prompts]
    barrier = threading.Barrier(len(prompts))

    def parallel(p):
        barrier.wait()
        return complete(p)

    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        mixed = list(pool.map(parallel, prompts))
    reuse = complete(short)
    chat_req = dict(
        model="minicpm5",
        messages=[{"role": "user", "content": "What is two plus three?"}],
        temperature=0,
        max_tokens=16,
        seed=0,
        return_token_ids=True,
    )
    chat = request("/v1/chat/completions", chat_req)
    choice = chat["choices"][0]
    assert choice["message"]["role"] == "assistant", choice
    token_list(chat["prompt_token_ids"])
    token_list(choice["token_ids"])
    return dict(
        models=models,
        serial=serial,
        mixed=mixed,
        reuse=reuse,
        chat_request=chat_req,
        chat=chat,
    )


def compare(a, b):
    rows = []

    def compare_row(name, x, y, prompt=None):
        try:
            aa, bb = token_list(x["ids"]), token_list(y["ids"])
            xi, yi = token_list(x["input"]), token_list(y["input"])
            n, m = len(aa), len(bb)
            size = max(n, m)
            unequal = [i for i in range(size) if i >= min(n, m) or aa[i] != bb[i]]
            ok = (
                not unequal
                and xi == yi
                and (prompt is None or (xi == prompt and n == 12))
            )
            rows.append(
                dict(
                    case=name,
                    ok=ok,
                    left=n,
                    right=m,
                    total=size,
                    matches=size - len(unequal),
                    first_mismatch=unequal[0] if unequal else None,
                    inputs_equal=xi == yi,
                )
            )
        except (ValueError, KeyError, IndexError, TypeError) as ex:
            rows.append(dict(case=name, ok=False, error=str(ex)))

    def cases(arm, key):
        items = arm.get(key)
        return items if isinstance(items, list) else []

    def get(items, i):
        return items[i] if i < len(items) else None

    for group in ("serial", "mixed"):
        left, right = cases(a, group), cases(b, group)
        rows.append(
            dict(
                case=group + "/count",
                ok=len(left) == len(right) == len(PROMPTS),
                left=len(left),
                right=len(right),
                expected=len(PROMPTS),
            )
        )
        for i, prompt in enumerate(PROMPTS):
            compare_row(f"{group}/{i}", get(left, i), get(right, i), prompt)
    compare_row("reuse", a.get("reuse"), b.get("reuse"), SHORT)
    for name, arm in [("native", a), ("generated", b)]:
        serial, mixed = cases(arm, "serial"), cases(arm, "mixed")
        compare_row(name + "/repeat", get(serial, 0), arm.get("reuse"), SHORT)
        for i, prompt in enumerate(PROMPTS):
            compare_row(
                f"{name}/serial_vs_mixed/{i}", get(serial, i), get(mixed, i), prompt
            )
    try:

        def chat(item):
            raw = item["chat"]
            return dict(
                input=raw["prompt_token_ids"], ids=raw["choices"][0]["token_ids"]
            )

        rows.append(
            dict(case="chat/request", ok=a["chat_request"] == b["chat_request"])
        )
        compare_row("chat", chat(a), chat(b))
    except (ValueError, KeyError, IndexError, TypeError) as ex:
        rows.append(dict(case="chat", ok=False, error=str(ex)))
    return dict(ok=all(r["ok"] for r in rows), cases=rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8000")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--compare", nargs=2, type=Path)
    args = p.parse_args(argv)
    if args.compare:
        try:
            result = compare(
                *(json.loads(f.read_text(encoding="utf-8-sig")) for f in args.compare)
            )
        except (ValueError, OSError, AttributeError, TypeError) as ex:
            result = dict(ok=False, error=str(ex))
    else:
        try:
            result = run(args.base)
            checks = compare(result, result)
            result["self_check"] = dict(
                ok=checks["ok"],
                cases=[r for r in checks["cases"] if r["case"].startswith("native/")],
            )
        except (
            ValueError,
            OSError,
            KeyError,
            TypeError,
            IndexError,
            AssertionError,
        ) as ex:
            result = dict(self_check=dict(ok=False, error=f"{type(ex).__name__}: {ex}"))
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not (result["ok"] if args.compare else result["self_check"]["ok"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
