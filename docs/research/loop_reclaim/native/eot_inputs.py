"""Frozen Huginn chat inputs, always using the original tokenizer and stop IDs."""
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from collections import Counter

from document_inputs import Batch

HERE=Path(__file__).parent
STOP=(65505,65508)
PLAN={94:(151,0,8),95:(152,8,16),96:(153,24,16)}
TASKS=("gsm8k","math500","humaneval")


def model():
    return Path(os.environ["LOOP_ROOT"])/"runtime/models/Huginn-3.5B"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prompt(r):
    q=r["prompt"]
    if r["dataset"]=="humaneval":
        return "Complete the Python function. Return only the missing code.\n\n"+q
    prefix="Solve the following math problem step by step.\n\nQuestion: "
    suffix="\nAnswer:"
    assert q.startswith(prefix) and q.endswith(suffix),r["id"]
    return "Give the final answer only, without an explanation.\n\n"+q[len(prefix):-len(suffix)]


def inputs(n):
    from tokenizers import Tokenizer
    seed,offset,size=PLAN[n]
    meta=json.loads((HERE/"sheet02/status.json").read_text())
    m=model()
    cohort=m.parent.parent/"data/loopspec_bench/cohort.json"
    assert digest(cohort)==meta["cohort_sha256"]
    assert json.loads((m/"generation_config.json").read_text())["eos_token_id"]==list(STOP)
    tok=Tokenizer.from_file(str(m/"tokenizer.json"))
    records=json.loads(cohort.read_text())["records"]
    samples=[r for r in records if r.get("answer")]
    assert len(samples)==15
    rng=random.Random(520913)
    chosen=[]
    for name in TASKS:
        pool=[r for r in records if r["dataset"]==name and not r.get("answer")]
        rng.shuffle(pool)
        chosen.append(pool[offset:offset+size])
    rng=random.Random(seed)
    ids,docs,final,info=[],[],[],[]
    def render(q,prior):
        chat="<|begin_text|>"
        messages=[]
        for s in [*prior,q]:
            a=prompt(s).strip()
            chat+="<|begin_header|>user<|end_header|>\n\n"+a+"<|end_turn|>"
            messages.append(dict(role="user",content=a))
            chat+="<|begin_header|>Huginn<|end_header|>\n\n"
            if s is not q:
                text=s["answer"].split("####")[-1].strip()
                chat+=text+"<|end_turn|>"
                messages.append(dict(role="assistant",content=text))
        return chat,messages
    for j in range(3*size):
        q=chosen[j%3][j//3]
        demos=rng.sample(samples,len(samples))
        chat,messages=render(q,demos)
        seq=tok.encode(chat,add_special_tokens=False).ids
        assert seq[0]==65504 and len(seq)>=1025
        assert len(tok.encode(render(q,[])[0],add_special_tokens=False).ids)<1025
        ids.append(q["id"])
        # Left truncation of preceding turns only. Preserve BOS, current question and header.
        docs.append(seq[:1]+seq[-1024:-1])
        final.append(seq[-1:])
        info.append(dict(id=q["id"],task=q["dataset"],examples=[v["id"] for v in demos],
                         full_tokens=len(seq),messages=messages))
    batch=Batch(ids,docs,list(range(len(ids))),final)
    batch.validate(64)
    assert all(len(v)==1024 for v in docs)
    return batch,info


def manifest(root):
    from transformers import PreTrainedTokenizerFast
    tok=PreTrainedTokenizerFast.from_pretrained(str(model()),local_files_only=True)
    seen=set()
    ids=set()
    old=set()
    stats=Counter()
    for key in [*(f"traffic{i:02}" for i in range(1,94)),"sweep01","sweep02"]:
        d=json.loads((root/(key+".json")).read_text())
        old.update(d["ids"])
        if key.startswith("traffic"):
            for h,seq in zip(d["inputs"],d["reference"],strict=True):
                if h in seen:
                    continue
                stats.update(histories=1,tokens=len(seq),stop=int(any(y in STOP for y in seq)))
                seen.add(h)
        else:
            seen.update(d["inputs"])
    entries={}
    for n in PLAN:
        b,rows=inputs(n)
        for i,r in enumerate(rows):
            ids2=tok.apply_chat_template(r.pop("messages"),tokenize=True,add_generation_prompt=True)
            if not isinstance(ids2,list):
                ids2=ids2["input_ids"]
            assert len(ids2)==r["full_tokens"] and ids2[:1]+ids2[-1024:]==b.docs[i]+b.suffixes[i]
            assert r["id"] not in r["examples"]
        fp=b.fingerprints()
        assert ids.isdisjoint(b.ids) and len(set(fp))==len(fp) and seen.isdisjoint(fp)
        entries[n]=dict(seed=PLAN[n][0],ids=b.ids,rows=rows,inputs=fp,old_queries=len(old.intersection(b.ids)))
        seen.update(fp)
        ids.update(b.ids)
    return dict(stop=list(STOP),files={k:digest(model()/k) for k in
        ("tokenizer.json","tokenizer_config.json","generation_config.json")},old=stats,batches=entries)


if __name__=="__main__":
    print(json.dumps(manifest(Path(sys.argv[1])),indent=2))
