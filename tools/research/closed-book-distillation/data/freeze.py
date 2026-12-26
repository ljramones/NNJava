"""Build frozen launch files and intervention vocabulary, then hash all fixture bytes."""
import hashlib
import json
from pathlib import Path
import shutil
from build_fixture import ROOT,read,rows,dump,COLOR,PEOPLE,OBJECTS,DEV_PEOPLE,DEV_OBJECTS

def main():
    shutil.copyfile(ROOT/'train/teaching.jsonl',ROOT/'train.jsonl')
    shutil.copyfile(ROOT/'dev/questions.jsonl',ROOT/'dev/gate.jsonl')
    canaries = read(ROOT/'dev/repeat.jsonl')
    canaries.append({'id':'learn-dev-001','case_id':'B5WN','question':canaries[0]['question'],'source':'The entry for the medallion records its color as copper.','format':'short'})
    rows(ROOT/'dev/canary.jsonl',canaries)
    rows(ROOT/'dev/canary-keys.jsonl',[{'id':r['id'],'answer':a} for r,a in zip(canaries,('silver','copper'))])
    rows(ROOT/'eval.jsonl',[q for name in ('reserved','late','retention') for q in read(ROOT/'sealed'/(name+'-questions.jsonl'))])
    dump(ROOT/'token-field-lexicon.json',{'color':list(COLOR)+['silver','copper'],'object':list(OBJECTS)+list(DEV_OBJECTS),'person':list(PEOPLE)+list(DEV_PEOPLE)})
    dump(ROOT/'dev/protocol.json',{
        'source_gate':'On 4 unrelated development documents with 2 versions and 2 tasks per document (8 question pairs), source completes at least 6/8 swapped pairs including >=3/4 two-field pairs. At least one two-field item has the first factual field correct and the later fact wrong or missing under the student while the source supplies both correctly, with the first fact emitted before any mention of the other field. Distinguish actual factual opening from correct generic prose stem, counted separately.',
        'canary':'Test both silver and copper canaries once under source and parent on dev. Select the lexicographically first ID for which source is correct and parent is wrong. Retain both results. The repeat-learning and independent cold-process reload must generate the selected answer correctly. If neither eligible, record failed demonstration. Full training only after both gates. Additional optimizer feasibility caps are set by main protocol.',
        'fully_correct':'Outcomes are obtained from emitted text using role-specific vocabularies and word-boundary matches. A field must emit one unique candidate from that role; contradictions, simple negations and unasserted placeholders do not count. Field fact accuracy drives primary full-pair scoring. Counterfactual pairs require both sides, and blind lexical decoding precedes label join. If multiple forms are emitted or formatting deviates, retain ordinary text for review.',
        'dev_file':'dev/gate.jsonl contains 16 source-capable records. Run the same IDs under student and source, then score ordered predictions using dev/check.py. Dev and training have distinct case IDs, entities and facts.',
        'panels':{'reserved':256,'late':128,'retention':32,'training':192},
        'blind':'All three eval-question files and consolidated eval.jsonl contain no source or key. Case ID is explicitly visible alongside each question, excluding unrelated retention. Exact prior reserved questions, source texts and keys remain in sealed/original byte for byte. Train generator uses exclusively teaching-documents. Only final audit/wrapping touches sealed questions. Protect filenames carrying keys and treat final metrics as post-training only.',
        'paired_structure':'Every two-field document pair changes exactly one response field, with 8 pairs for each semantic type × changing position configuration. In the 16 pairs changing the second response field, both versions share a correct first factual response and have different correct second responses. The complete calibration and factual counts are in audit.json.',
        'boundaries':'Original question wording, finite off-source role names offered in two-field prompts, and the bounded four-color lexicon delimit results. Full-score success on two-field answers counts factual content regardless of format; reported later positions and ordering require that facts actually occur in requested sequence.'
    })
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=ROOT/'SHA256SUMS')
    (ROOT/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(ROOT))+'\n' for p in files))
if __name__=='__main__':main()
