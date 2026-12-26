"""Offline tokenizer and split audit. No model import or device access."""
import hashlib, importlib.metadata, json, re
from pathlib import Path
from tokenizers import Tokenizer
from make_fixture import COLORS, ROOT, FAMILIES, dump, examples, verify, write_lines
from rubric import extract_answer

ASSETS = Path("/private/tmp/step23-arch/assets/loop")

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def recover_answer(row):
    # Read only prompt text and the family grammar. Derive the answer without
    # reading the generator's target index, paint permutation or answer key.
    templates=FAMILIES[row["split"]][row["family"]][1]
    def parse(template,text):
        pattern=re.escape(template)
        for key in ("n","o","c"):
            pattern=pattern.replace(re.escape("{"+key+"}"),"(?P<"+key+">[A-Za-z]+)")
        return re.fullmatch(pattern,text)
    lines=row["prompt"].splitlines()
    question=lines[1].removeprefix("Question: ")
    entities={}
    colors={}
    for sentence in re.findall(r"[^.]+\.",lines[0]):
        sentence=sentence.strip()
        bind=parse(templates[0],sentence)
        measure=parse(templates[1],sentence)
        assert bool(bind) != bool(measure),sentence
        if bind: entities[bind["n"]]=bind["o"]
        else: colors[measure["o"]]=measure["c"]
    direct=parse(templates[2],question)
    two_hop=parse(templates[3],question)
    assert bool(direct) != bool(two_hop),question
    return colors[direct["o"]] if direct else colors[entities[two_hop["n"]]]


def main():
    rows=list(examples())
    verify(rows)
    tokenizer=Tokenizer.from_file(str(ASSETS/"tokenizer.json"))
    choice_ids={}
    for color in COLORS:
        ids=tokenizer.encode(" "+color,add_special_tokens=False).ids
        assert len(ids)==1 and tokenizer.decode(ids)==" "+color
        choice_ids[color]=ids[0]
    encoded=[]
    for r in rows:
        token_ids=tokenizer.encode(r["prompt"],add_special_tokens=False).ids
        assert tokenizer.decode(token_ids)==r["prompt"],r["id"]
        for c in COLORS:
            assert token_ids+[choice_ids[c]]==tokenizer.encode(r["prompt"]+" "+c,add_special_tokens=False).ids
        assert extract_answer(" "+r["answer"])==recover_answer(r)==r["answer"],r["id"]
        encoded.append(dict(id=r["id"],tokens=token_ids))
    write_lines(ROOT/"token-ids.jsonl",encoded)
    public=ROOT/"inputs"
    public.mkdir(exist_ok=True)
    def view(r):
        return {k:v for k,v in r.items() if k!="answer"}
    for split in FAMILIES:
        write_lines(public/(split+".jsonl"),[view(r) for r in rows if r["split"]==split and r["rendering"]=="primary"])
    write_lines(public/"wording.jsonl",[view(r) for r in rows if r["rendering"]=="wording"])
    write_lines(ROOT/"answers.jsonl",[{"id":r["id"],"answer":r["answer"]} for r in rows])
    dump(ROOT/"token-audit.json",dict(tokenizer_sha256=sha(ASSETS/"tokenizer.json"),choice_ids=choice_ids,
                                      version=importlib.metadata.version("tokenizers"),
                                      items=len(rows),total_prompt_tokens=sum(len(v["tokens"]) for v in encoded),
                                      min_prompt_tokens=min(len(v["tokens"]) for v in encoded),
                                      max_prompt_tokens=max(len(v["tokens"]) for v in encoded),
                                      token_ids_sha256=sha(ROOT/"token-ids.jsonl"),
                                      rule_reader_correct=len(rows),wording_controls_designated_for_proposal_use=False))
    paths=sorted(p for p in ROOT.rglob("*") if p.is_file() and p.name!="SHA256SUMS" and "__pycache__" not in p.parts)
    (ROOT/"SHA256SUMS").write_text("".join(sha(p)+"  "+str(p.relative_to(ROOT))+"\n" for p in paths))
    print((ROOT/"token-audit.json").read_text())

if __name__=="__main__":
    main()
