"""Transcript -> trade-call intents. Keyword prefilter, then an LLM returning strict JSON."""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from config import UNDERLYINGS, Config, get_secret
from manifest import fingerprint as hash_text

INTENTS = ["ENTRY_BUY", "ENTRY_SELL", "EXIT", "BOOK_PARTIAL", "SL_SET", "SL_TRAIL", "TARGET_SET",
           "CONDITIONAL", "COMMENTARY"]
ENTRY_INTENTS = ("ENTRY_BUY", "ENTRY_SELL", "CONDITIONAL")

KEYWORDS = re.compile(
    r"\b(buy|bye|sell|exit|entry|enter|book|target|sl|stop\s*loss|stoploss|trail|call|put|ce|pe|"
    r"breakout|break\s*down|above|below|long|short|hold|cost|profit|loss|lo|le\s*lo|becho|bech|kharid|nikal|"
    r"nikl|upar|neeche|niche)\b|खरीद|बेच|निकल|टारगेट|टार्गेट|स्टॉप|एंट्री|एग्जिट|बाय|सेल|बुक|ऊपर|नीचे|कॉल|पुट|लेलो|ले लो",
    re.I)

SYSTEM = """You label an Indian index-options live stream transcript (Hindi, Hinglish, English, speech-to-text with errors).
Report every trade instruction the speaker gives to viewers about NIFTY, BANKNIFTY or SENSEX or their options.
Only report utterances listed under CLASSIFY; CONTEXT lines are for understanding only.

intent:
ENTRY_BUY / ENTRY_SELL: an instruction to open now. ENTRY_SELL means writing/shorting an option. "Sell" that means closing a bought position is EXIT.
CONDITIONAL: an entry that depends on a price level not yet reached ("120 ke upar buy"). Set condition_level, condition_direction and side.
EXIT, BOOK_PARTIAL, SL_SET, SL_TRAIL, TARGET_SET: management of an open trade.
COMMENTARY: everything else, including hindsight ("maine bola tha buy"), teaching, hypotheticals, and reading button or indicator labels aloud. Omit commentary unless it is borderline.

Rules:
- COMMENTARY also covers: setting up or explaining charts and indicators ("add the call chart"), general method or
  discipline advice, reporting points already made, reading out moving prices, an indicator showing "sell" or "buy",
  praising screenshots, and analogies. An ENTRY needs him telling viewers to take a particular trade now or at a level.
- A buying zone, buying range or resting bid ("buy between X and Y", "bid at X") IS an instruction to enter:
  CONDITIONAL, side BUY, condition_direction "below", condition_level = the upper end of the zone, with its
  stop loss and target. Saying where viewers should buy is a call, even without the word "now".
- A stop loss or target said with an entry, or in the lines just after it, goes inside that entry item; if several
  targets are given, target_price is the first. Never output SL/TARGET items without a number.
- option_type: take it from the sentence, or from what he recently said about which side he is trading.
- A strike (e.g. 25350 or "350 call") is not a price: never put it in entry_price, sl_price or target_price.
- quote: copy the exact consecutive transcript words that complete the instruction (the listener can act once they end).
- Numbers: 0 means not stated. entry_price/sl_price/target_price are absolute levels; sl_points/target_points are distances ("10 point ka SL").
- level_basis: "index" if the levels are index spot levels, "premium" if option premium.
- sl_to_cost: true for "SL cost pe / cost to cost".
- underlying/strike: only what the speech says; leave empty/0 otherwise. The screen label is given for context only.
- side: BUY or SELL for entries, otherwise empty.
- Do not drop or change a call because of what is said later; abandoned calls still count.
- is_repeat: true if this restates an instruction already given shortly before.
- confidence 0..1: how sure you are that this is a real, current instruction with the fields right."""


def _schema() -> dict:
    s, n, b = {"type": "string"}, {"type": "number"}, {"type": "boolean"}
    props = {"utterance_id": {"type": "integer"}, "quote": s, "intent": {"type": "string", "enum": INTENTS},
             "underlying": {"type": "string", "enum": ["", *UNDERLYINGS]}, "strike": n,
             "option_type": {"type": "string", "enum": ["", "CE", "PE"]},
             "side": {"type": "string", "enum": ["", "BUY", "SELL"]}, "entry_price": n, "sl_price": n,
             "sl_points": n, "sl_to_cost": b, "target_price": n, "target_points": n, "condition_level": n,
             "condition_direction": {"type": "string", "enum": ["", "above", "below"]},
             "level_basis": {"type": "string", "enum": ["premium", "index", "unknown"]},
             "is_repeat": b, "confidence": n}
    item = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    return {"type": "object", "properties": {"calls": {"type": "array", "items": item}},
            "required": ["calls"], "additionalProperties": False}


def utterances(words: pd.DataFrame, gap_ms: int = 700, max_ms: int = 12_000) -> list[dict]:
    out, cur = [], []
    for w in words.itertuples():
        if cur and (w.start_ms - cur[-1].end_ms > gap_ms or w.end_ms - cur[0].start_ms > max_ms
                    or str(cur[-1].word).endswith(("?", "।", "."))):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return [{"id": i, "start_ms": int(u[0].start_ms), "end_ms": int(u[-1].end_ms),
             "text": " ".join(str(w.word) for w in u),
             "words": [(str(w.word), int(w.start_ms), int(w.end_ms)) for w in u]}
            for i, u in enumerate(out)]


def chunks(utts: list[dict], core: int = 40, context: int = 8, prefilter: bool = True):
    """(context+core+context, ids to classify). With the prefilter only keyword lines are classified,
    which saves a weak or paid model work but loses calls phrased without those words."""
    hits = [u["id"] for u in utts if not prefilter or KEYWORDS.search(u["text"])]
    i = 0
    while i < len(hits):
        first = hits[i]
        ids = [h for h in hits[i:] if h < first + core]
        i += len(ids)
        yield utts[max(first - context, 0): ids[-1] + context + 1], set(ids)


def _prompt(chunk, ids, screen_label) -> str:
    lines = [f"[{u['id']}] {'CLASSIFY' if u['id'] in ids else 'CONTEXT'} t={u['start_ms'] / 1000:.1f}s "
             f"screen={screen_label(u['end_ms'])!r}: {u['text']}" for u in chunk]
    return "\n".join(lines)


def system_prompt(cfg: Config) -> str:
    return SYSTEM + (f"\nAbout this speaker: {cfg.channel_notes}" if cfg.channel_notes else "")


def _anthropic(cfg: Config, prompt: str) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=get_secret("ANTHROPIC_API_KEY"), max_retries=4)
    with client.beta.messages.stream(
            model=cfg.llm_model, max_tokens=32000, system=system_prompt(cfg),
            messages=[{"role": "user", "content": prompt}],
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": _schema()}}) as stream:
        msg = stream.get_final_message()
    if msg.stop_reason != "end_turn":
        raise RuntimeError(f"LLM returned no usable output: stop_reason={msg.stop_reason}")
    return "".join(b.text for b in msg.content if b.type == "text")


def _openai(cfg: Config, prompt: str) -> str:
    from openai import OpenAI
    client = OpenAI(api_key=get_secret("OPENAI_API_KEY"), base_url=cfg.llm_base_url or None, max_retries=4)
    resp = client.chat.completions.create(
        model=cfg.llm_model,
        messages=[{"role": "system", "content": system_prompt(cfg)}, {"role": "user", "content": prompt}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "calls", "strict": True, "schema": _schema()}})
    if resp.choices[0].finish_reason != "stop":
        raise RuntimeError(f"LLM returned no usable output: {resp.choices[0].finish_reason}")
    return resp.choices[0].message.content


def parse_reply(text: str) -> list[dict]:
    """For models without schema enforcement: take the JSON object out of the reply and force field types.
    Anything unusable raises, so a bad reply is retried rather than silently losing calls."""
    calls = json.loads(text[text.index("{"): text.rindex("}") + 1])["calls"]
    fields = _schema()["properties"]["calls"]["items"]["properties"]
    out = []
    for raw in calls:
        item = {}
        for key, spec in fields.items():
            value = raw.get(key)
            if spec["type"] == "number":
                item[key] = float(value or 0)
            elif spec["type"] == "boolean":
                item[key] = value is True or str(value).lower() == "true"
            else:
                value = str(value or "")
                allowed = spec.get("enum")
                item[key] = value if not allowed or value in allowed else ("unknown" if "unknown" in allowed else "")
        if item["intent"] not in INTENTS:
            raise ValueError(f"unknown intent in reply: {raw.get('intent')!r}")
        item["utterance_id"], item["strike"] = int(raw["utterance_id"]), int(item["strike"])
        out.append(item)
    return out


def _colab(cfg: Config, prompt: str) -> str:
    """Colab's built-in Gemini access: no API key, only works inside a notebook kernel."""
    from google.colab import ai  # type: ignore
    full = (f"{system_prompt(cfg)}\n\nReply with one JSON object and nothing else, matching this JSON schema:\n"
            f"{json.dumps(_schema())}\n\nTRANSCRIPT:\n{prompt}")
    error = None
    for attempt in range(3):
        try:
            reply = ai.generate_text(full, model_name=cfg.llm_model)
            return json.dumps({"calls": parse_reply(reply)}, ensure_ascii=False)
        except Exception as exc:  # usage limits and malformed replies both deserve another try
            error = exc
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Colab AI failed 3 times: {type(error).__name__}: {error}")


def _ollama_url(cfg: Config, path: str) -> str:
    return (cfg.llm_base_url or "http://127.0.0.1:11434").rstrip("/") + path


def _ollama(cfg: Config, prompt: str) -> str:
    resp = requests.post(_ollama_url(cfg, "/api/chat"), timeout=900, json={
        "model": cfg.llm_model, "stream": False, "think": cfg.llm_think, "format": _schema(),
        "options": {"temperature": 0, "seed": 7, "num_ctx": cfg.llm_num_ctx},
        "messages": [{"role": "system", "content": system_prompt(cfg)}, {"role": "user", "content": prompt}]})
    if resp.status_code != 200:
        raise RuntimeError(f"ollama {resp.status_code}: {resp.text[:300]}")
    body = resp.json()
    used = body.get("prompt_eval_count", 0) + body.get("eval_count", 0)
    if body.get("done_reason") != "stop" or used >= cfg.llm_num_ctx:
        raise RuntimeError(f"LLM output unusable (done_reason={body.get('done_reason')}, tokens={used}); "
                           "raise llm_num_ctx")
    return body["message"]["content"]


def _keyword(chunk, ids) -> list[dict]:
    """No-LLM smoke-test fallback. Low confidence on purpose: everything goes to review."""
    rules = [("EXIT", r"\bexit|nikal"), ("ENTRY_BUY", r"\bbuy\b|kharid|le\s*lo"), ("ENTRY_SELL", r"\bsell\b|becho"),
             ("BOOK_PARTIAL", r"\bbook"), ("SL_SET", r"\bsl\b|stop\s*loss"), ("TARGET_SET", r"target")]
    out = []
    for u in chunk:
        hit = next((name for name, rx in rules if u["id"] in ids and re.search(rx, u["text"], re.I)), None)
        if hit:
            out.append({"utterance_id": u["id"], "quote": u["text"], "intent": hit, "confidence": 0.3,
                        "side": {"ENTRY_BUY": "BUY", "ENTRY_SELL": "SELL"}.get(hit, "")})
    return out


def phrase_times(utt: dict, quote: str) -> tuple[int, int, bool]:
    """(start_ms, end_ms, exact) of the quoted words; falls back to the utterance (later, never earlier)."""
    norm = lambda s: re.sub(r"[^\w\u0900-\u097F]", "", s.lower())
    words = [norm(w) for w, _, _ in utt["words"]]
    target = [t for t in (norm(x) for x in quote.split()) if t]
    for i in range(len(words) - len(target) + 1) if target else []:
        if words[i:i + len(target)] == target:
            return utt["words"][i][1], utt["words"][i + len(target) - 1][2], True
    return utt["start_ms"], utt["end_ms"], False


def _ask(cfg: Config, prompts: list[str], cached: dict, save=None) -> tuple[list, dict]:
    """One request per chunk. They are independent, so cloud models get several at once (a local GPU one).
    Each reply is saved as it arrives, so a failure or disconnect never pays for the same chunk twice."""
    call = {"anthropic": _anthropic, "openai": _openai, "ollama": _ollama, "colab": _colab}[cfg.llm_provider]
    # keyed by model and instructions too, so switching models never reuses another model's reply
    prefix = f"{cfg.llm_provider}:{cfg.llm_model}:{hash_text(system_prompt(cfg), cfg.llm_think)}\n"
    raw = {prefix + p: cached[prefix + p] for p in prompts if prefix + p in cached}
    todo = [p for p in prompts if prefix + p not in raw]
    workers = 1 if cfg.llm_provider == "ollama" else max(cfg.llm_parallel, 1)
    print(f"  intent: {len(todo)} requests to make ({len(raw)} already saved), {workers} at a time", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(call, cfg, p): p for p in todo}
        error = None
        for done, future in enumerate(as_completed(futures), 1):
            try:
                raw[prefix + futures[future]] = future.result()
            except Exception as exc:  # keep collecting the others before giving up
                error = exc
                continue
            if save:
                save(raw)
            print(f"  intent: {done}/{len(todo)} done", flush=True)
    if error:
        raise error
    return [json.loads(raw[prefix + p])["calls"] for p in prompts], raw


def extract(cfg: Config, words: pd.DataFrame, screen: pd.DataFrame, cached: dict,
            save=None) -> tuple[list[dict], dict]:
    """cached maps prompt -> raw model reply, so reruns cost nothing and are deterministic."""
    def screen_label(ms):
        seen = screen[(screen.media_ms <= ms) & (screen.underlying.fillna("") != "")] if len(screen) else screen
        if not len(seen):
            return ""
        labels = []
        for r in seen[seen.media_ms == seen.media_ms.iloc[-1]].itertuples():
            label = " ".join(str(x) for x in (r.underlying, "" if pd.isna(r.strike) else int(r.strike),
                                               r.option_type if isinstance(r.option_type, str) else "") if x != "")
            if label not in labels:
                labels.append(label)
        return " | ".join(labels)

    utts, found = utterances(words), {}
    small = cfg.llm_provider in ("ollama", "keyword")
    parts = list(chunks(utts, core=20 if small else 60, prefilter=small or cfg.llm_prefilter))
    replies, raw = [], {}
    if cfg.llm_provider == "keyword":
        replies = [_keyword(chunk, ids) for chunk, ids in parts]
    else:
        replies, raw = _ask(cfg, [_prompt(chunk, ids, screen_label) for chunk, ids in parts], cached, save)
    for (chunk, ids), items in zip(parts, replies):
        for item in items:
            if item["intent"] == "COMMENTARY" or item["utterance_id"] not in ids:
                continue
            utt = utts[item["utterance_id"]]
            start, end, exact = phrase_times(utt, item.get("quote", ""))
            found[(utt["id"], item["intent"], item.get("strike"), item.get("option_type"), item.get("side"))] = {
                **item, "media_start_ms": start, "media_end_ms": end, "quote_matched": exact,
                "raw_text": utt["text"], "spoken_underlying": item.get("underlying", ""),
                "spoken_strike": item.get("strike", 0), "spoken_option_type": item.get("option_type", "")}
    if cfg.llm_provider == "ollama" and raw:  # free the GPU for the next video's transcription
        requests.post(_ollama_url(cfg, "/api/generate"), json={"model": cfg.llm_model, "keep_alive": 0}, timeout=60)
    return tidy(sorted(found.values(), key=lambda c: c["media_end_ms"])), raw


def tidy(calls: list[dict]) -> list[dict]:
    """Deterministic clean-up of model output: empty level rows carry nothing; a strike is not a price."""
    out = []
    for c in calls:
        c = dict(c)
        strike = int(c.get("spoken_strike") or 0)
        for key in ("entry_price", "sl_price", "target_price"):
            price = c.get(key) or 0
            if price and price >= 5000 and c.get("level_basis") != "index" and (not strike or price == strike):
                c[key] = 0
        if c["intent"] in ("SL_SET", "SL_TRAIL") and not (c.get("sl_price") or c.get("sl_points") or c.get("sl_to_cost")):
            continue
        if c["intent"] == "TARGET_SET" and not (c.get("target_price") or c.get("target_points")):
            continue
        out.append(c)
    return out


def call_id(video_id: str, call: dict) -> str:
    return f"{video_id}-{call['media_end_ms']:09d}-{call['intent']}"


def merge_repeats(calls: list[dict], window_s: int) -> list[dict]:
    """Same entry restated within the window (no exit between) collapses into the first one.
    Levels first stated in a repeat are kept as later modifications."""
    out, open_entries = [], {}
    for c in calls:
        key = (c.get("underlying"), c.get("strike"), c.get("option_type"), c.get("side"))
        if c["intent"] == "EXIT":
            open_entries = {k: v for k, v in open_entries.items() if c.get("underlying") not in ("", None, k[0])}
        if c["intent"] in ENTRY_INTENTS:
            first = open_entries.get(key)
            if first and (c["media_end_ms"] - first["last_ms"] <= window_s * 1000):
                first["last_ms"] = c["media_end_ms"]
                for field, intent_name in (("sl_price", "SL_SET"), ("sl_points", "SL_SET"),
                                           ("target_price", "TARGET_SET"), ("target_points", "TARGET_SET")):
                    if c.get(field) and not first["call"].get(field):
                        out.append({**c, "intent": intent_name, "merged_into": first["call"]["call_id"]})
                        break
                continue
            open_entries[key] = {"call": c, "last_ms": c["media_end_ms"]}
        out.append(c)
    return out
