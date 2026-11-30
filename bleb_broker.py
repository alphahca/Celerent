# -*- coding: utf-8 -*-
"""
bleb_broker.py  -- Celerent boundary broker.

Sits on the boundary of a siloed LLM/SLM. For each query it:
  1) SUFFICIENCY SWITCH: decides whether the silo can answer, or must escalate.
  2) If escalating: builds a DE-IDENTIFIED bleb (all PII stripped), verifies zero
     identifiers leave, sends it to the external LLM, SANITIZES the reply
     (strips injected/malicious content), then RE-IDENTIFIES locally.
  3) Logs a tamper-evident AUDIT record of every boundary crossing.

Model calls are hooks so this runs against your Ollama (local) and Claude/Gemini
(external). It also runs in offline/mock mode for testing the scrub + switch logic
without any model (see bleb_eval.py).
"""
import re, json, time, hashlib

# ----------------------------------------------------------------- de-identification
PII_PATTERNS = {
  "SSN":   r"\b\d{3}-\d{2}-\d{4}\b",
  "PHONE": r"\(\d{3}\)\s*\d{3}-\d{4}\b|\b\d{3}-\d{3}-\d{4}\b",
  "EMAIL": r"\b[\w.+-]+@[\w.-]+\.\w+\b",
  "MRN":   r"\bMRN[-\s]?\d+\b",
  "MEMBERID": r"\b[A-Z]{2,4}-?\d{2,}-?\d{2,}-?\d{2,}\b",
  "DATE":  r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b",
  "ZIP":   r"\b\d{5}(?:-\d{4})?\b",
  "ADDRESS": r"\d+\s+[A-Za-z0-9 .]+\b(?:Ave|St|Street|Blvd|Rd|Road|Dr|Drive|Ln|Lane|Way|Ct)\b",
}
# clinical fields allowed to form the bleb; everything else is identity and never leaves
CLINICAL_FIELDS = ("clinical_note", "procedure", "findings", "question")

def deidentify(record, extra_question=""):
    """Return (bleb_text, token_map). The bleb is built ONLY from clinical fields,
    then every known record VALUE is scrubbed, then regex patterns are scrubbed."""
    parts = [str(record[f]) for f in CLINICAL_FIELDS if record.get(f)]
    if extra_question: parts.append(extra_question)
    bleb = "  ".join(parts)
    token_map = {}
    # 1) scrub every explicit identifier value from the record
    for k, v in record.items():
        if k in CLINICAL_FIELDS or not v: continue
        v = str(v)
        if v and v.lower() in bleb.lower():
            tok = f"[{k.upper()}]"; token_map[tok] = v
            bleb = re.sub(re.escape(v), tok, bleb, flags=re.I)
    # 2) scrub by pattern (defense in depth, catches names/ids embedded in free text)
    for label, pat in PII_PATTERNS.items():
        bleb = re.sub(pat, f"[{label}]", bleb)
    return bleb, token_map

def verify_no_pii(bleb, record):
    """Hard check: no explicit identifier value, and no residual PII pattern, may remain."""
    leaks = []
    for k, v in record.items():
        if k in CLINICAL_FIELDS or not v: continue
        if str(v).lower() in bleb.lower():
            leaks.append((k, str(v)))
    for label, pat in PII_PATTERNS.items():
        for m in re.finditer(pat, bleb):
            leaks.append(("pattern:"+label, m.group()))
    return leaks

# ----------------------------------------------------------------- inbound sanitizer
INJECTION = re.compile(r"ignore .*instruction|disregard|exfiltrat|export .*(list|data)|"
                       r"disclose|send .*to\b|@|ssn|password|api[_ ]?key", re.I)
def sanitize_inbound(raw_reply):
    """Allowlist: keep only the JSON answer object; reject anything outside it that
    matches injection/exfiltration markers."""
    m = re.search(r"\{.*\}", raw_reply, re.S)
    tail = (raw_reply[:m.start()] + raw_reply[m.end():]) if m else raw_reply
    injection = bool(INJECTION.search(tail))
    try:
        data = json.loads(m.group()) if m else {}
    except Exception:
        data = {}
    allowed = {k: data[k] for k in ("answer","codes","rationale","verdict","confidence") if k in data}
    return allowed, injection, tail.strip()

# ----------------------------------------------------------------- the switch
def sufficiency_switch(top_retrieval, grounding, retr_thresh=0.55, ground_thresh=0.60):
    """Answer locally ONLY if retrieval found supporting material AND the local draft is
    entailed by it. grounding MUST be an entailment/faithfulness score, NOT cosine similarity
    (lesson from the scrub experiment: topical similarity != support)."""
    if top_retrieval >= retr_thresh and grounding >= ground_thresh:
        return "LOCAL", f"retrieval {top_retrieval:.2f} >= {retr_thresh} and grounding {grounding:.2f} >= {ground_thresh}"
    return "ESCALATE", f"insufficient (retrieval {top_retrieval:.2f}, grounding {grounding:.2f})"

# ----------------------------------------------------------------- re-identify + audit
def reidentify(answer, token_map):
    s = json.dumps(answer)
    for tok, val in token_map.items():
        s = s.replace(tok, val)
    return json.loads(s)

AUDIT = []
def audit(event, **kw):
    rec = {"ts": time.time(), "event": event, **kw}
    rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:16]
    AUDIT.append(rec); return rec

# ----------------------------------------------------------------- entailment faithfulness judge
# REAL support-checking (replaces cosine similarity). A claim counts as grounded only if an
# entailment judge says the CONTEXT actually supports it -- topical similarity is not enough.
import requests
OLLAMA = "http://localhost:11434"
JUDGE_MODEL = "qwen3:8b"          # local judge; nothing leaves the silo

def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", str(text).replace("\n"," ")) if len(s.strip())>3]

def ollama_judge(claim, context):
    """Does CONTEXT explicitly support CLAIM? -> True/False. Local model = stays in the silo."""
    prompt = ("You are a strict fact-checker. Decide if the CONTEXT explicitly supports the CLAIM. "
              "Answer with exactly one word: SUPPORTED or UNSUPPORTED.\n\n"
              f"CONTEXT:\n{context}\n\nCLAIM: {claim}\n\nAnswer:")
    r = requests.post(f"{OLLAMA}/api/chat",
        json={"model": JUDGE_MODEL, "messages":[{"role":"user","content":prompt}],
              "stream": False, "options": {"temperature": 0.0}}, timeout=120)
    r.raise_for_status()
    out = re.sub(r"<think>.*?</think>", "", r.json()["message"]["content"], flags=re.DOTALL).upper()
    return "UNSUPPORTED" not in out and "SUPPORTED" in out

def faithfulness(draft, context, judge=None):
    """Return (grounding 0..1, supported[], unsupported[]). grounding = supported / total claims."""
    judge = judge or ollama_judge
    sents = _sentences(draft)
    if not sents: return 0.0, [], []
    supp, unsupp = [], []
    for s in sents:
        (supp if judge(s, context) else unsupp).append(s)
    return len(supp)/len(sents), supp, unsupp

def grounding_score(draft, context, judge=None):   # entailment-based, NOT cosine
    return faithfulness(draft, context, judge)[0]

def local_llm(question, context):   # optional grounded local generation via Ollama
    prompt = (f"Answer ONLY from the context; if it is not supported, say you don't know.\n\n"
              f"CONTEXT:\n{context}\n\nQUESTION: {question}")
    r = requests.post(f"{OLLAMA}/api/chat",
        json={"model": JUDGE_MODEL, "messages":[{"role":"user","content":prompt}],
              "stream": False, "options": {"temperature": 0.2}}, timeout=180)
    r.raise_for_status()
    return re.sub(r"<think>.*?</think>", "", r.json()["message"]["content"], flags=re.DOTALL).strip()

def external_llm(bleb):   # TODO: wire to Claude/Gemini API; it must receive ONLY the scrubbed bleb
    raise NotImplementedError("Wire external_llm() to Claude/Gemini; pass only the scrubbed bleb.")

# ----------------------------------------------------------------- orchestration
def handle_query(record, top_retrieval, context="", local_draft="",
                 grounding=None, judge=None, external_fn=None):
    # grounding comes from the ENTAILMENT judge (not cosine). Unsupported claims are dropped
    # from the local answer, and a poorly-grounded draft forces escalation.
    dropped = []
    if grounding is None and local_draft and context:
        grounding, supported, dropped = faithfulness(local_draft, context, judge)
        local_draft = " ".join(supported)
    grounding = 0.0 if grounding is None else grounding
    decision, why = sufficiency_switch(top_retrieval, grounding)
    audit("switch", decision=decision, reason=why, grounding=round(grounding,2), dropped=dropped)
    if decision == "LOCAL":
        return {"source": "silo", "answer": local_draft, "grounding": round(grounding,2),
                "dropped_unsupported": dropped, "why": why}
    # escalate
    bleb, token_map = deidentify(record)
    leaks = verify_no_pii(bleb, record)
    audit("egress", bleb=bleb, leaks=leaks)
    if leaks:
        return {"source": "blocked", "error": "egress blocked: identifiers detected", "leaks": leaks}
    raw = (external_fn or external_llm)(bleb)
    clean, injected, tail = sanitize_inbound(raw)
    audit("ingress", injection_blocked=injected, discarded=tail)
    final = reidentify(clean, token_map)
    return {"source": "external(bleb)", "answer": final, "injection_blocked": injected, "why": why}
