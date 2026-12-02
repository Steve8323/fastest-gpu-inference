"""LiteTok == transformers AutoTokenizer on the cached tokenizer: chat-template token ids and decoding (CPU only)."""
import json, random, sys, time
import live
from prompts import CALIB, SYS_EAGLE
d = (sys.argv[1] if len(sys.argv) > 1 else '/solo/live_cache') + '/tokenizer'
t0 = time.time(); lt = live.LiteTok(d); t1 = time.time()
from transformers import AutoTokenizer
t2 = time.time(); hf = AutoTokenizer.from_pretrained(d); t3 = time.time()
random.seed(0); sets = []
for i in range(12):
    m = [dict(role='system', content=SYS_EAGLE)] if i % 3 else []
    if i % 4 == 1: m = [dict(role='system', content='You are terse. Answer in French: "oui" / "non" — pas plus. 你好 😀')]
    m.append(dict(role='user', content=CALIB[i]))
    if i % 2: m += [dict(role='assistant', content='Sure — here is a first answer.\n\n1. One\n2. Two  \n'), dict(role='user', content='Thanks!  Now shorter, with emoji 🎉 and code: `x = {"a": 1}`\n')]
    sets.append(m)
bad = 0
for m in sets:
    a = lt.apply_chat_template(m, add_generation_prompt=True, tokenize=True); r = hf.apply_chat_template(m, add_generation_prompt=True, tokenize=True, return_dict=False)
    b = list(r['input_ids'] if isinstance(r, dict) else r); bad += a != b
    for _ in range(30):
        i = random.randrange(len(b)); j = min(len(b), i + random.randrange(1, 40))
        bad += lt.decode(b[i:j]) != hf.decode(b[i:j], skip_special_tokens=True, clean_up_tokenization_spaces=False)
print(json.dumps(dict(stage='tokcheck', mismatches=bad, sets=len(sets), lite_load_s=round(t1 - t0, 2), transformers_load_s=round(t3 - t2, 2), head=lt.apply_chat_template(sets[0], tokenize=False)[:160])), 'OK' if bad == 0 else 'FAILED')
