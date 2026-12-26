"""Compare the adapter's IDs with Hugging Face tokenizers (the hash-pinned NNJava reference environment).

Usage: python -I hf_oracle.py TOKENIZER_JSON EXCHANGE_JSONL OUTPUT_JSON

Hugging Face always splits the 17 special added tokens out of the text, so it is compared with the adapter's
"special" mode (all controls parsed). For texts without a control spelling that mode equals plain encoding, which the
second count states. Inputs the adapter refused are reported with what Hugging Face did instead, never compared.
"""
import hashlib
import json
import sys

import tokenizers

tokenizer_path, exchange_path, output_path = sys.argv[1:4]
raw = open(tokenizer_path, "rb").read()
tok = tokenizers.Tokenizer.from_str(raw.decode("utf-8"))
specials = [t.content for t in tok.get_added_tokens_decoder().values() if t.special]
matched = plain_matched = mismatched = refused = 0
refused_hf_ok = refused_hf_error = 0
first = None
by_category = {}
with open(exchange_path, encoding="utf-8") as stream:
    for line in stream:
        row = json.loads(line)
        cat = by_category.setdefault(row["category"], {"matched": 0, "mismatched": 0, "refused_by_adapter": 0})
        text, ids = row["text"], row["special"]
        if ids is None:
            refused += 1
            cat["refused_by_adapter"] += 1
            try:
                text.encode("utf-8")
                tok.encode(text, add_special_tokens=False)
                refused_hf_ok += 1  # e.g. a missing byte silently dropped by the oracle
            except Exception:
                refused_hf_error += 1  # e.g. a lone surrogate cannot even be passed
            continue
        expected = tok.encode(text, add_special_tokens=False).ids
        if expected == ids:
            matched += 1
            cat["matched"] += 1
            if row["plain"] == ids and not any(s in text for s in specials):
                plain_matched += 1
        else:
            mismatched += 1
            cat["mismatched"] += 1
            if first is None:
                at = next((i for i, (a, b) in enumerate(zip(expected, ids)) if a != b), min(len(expected), len(ids)))
                first = {"index": row["index"], "category": row["category"], "position": at,
                         "oracle": expected[max(0, at - 3):at + 3], "adapter": ids[max(0, at - 3):at + 3]}
result = {
    "oracle": "huggingface tokenizers " + tokenizers.__version__,
    "tokenizer_json_sha256": hashlib.sha256(raw).hexdigest(),
    "exchange_sha256": hashlib.sha256(open(exchange_path, "rb").read()).hexdigest(),
    "compared": matched + mismatched, "matched": matched, "mismatched": mismatched,
    "matched_without_control_spellings_equal_to_plain": plain_matched,
    "adapter_refusals_not_compared": refused,
    "of_which_oracle_encoded_anyway": refused_hf_ok, "of_which_oracle_rejected": refused_hf_error,
    "first_mismatch": first, "by_category": by_category,
}
json.dump(result, open(output_path, "w"), indent=1, sort_keys=True)
print(json.dumps({k: v for k, v in result.items() if k != "by_category"}, indent=1))
