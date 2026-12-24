"""Audit the frozen 800–919 reader inputs and export gold-evidence controls."""

import json
from pathlib import Path

from clean import digest
from musique_trial import prepare
from page_trial import normalize
from support_check import Tokens


def visible(text, references):
    normalized = normalize(text)
    return any(normalize(ref) in normalized for ref in references if normalize(ref))


def main():
    body, count, cases = prepare()
    source = digest(body)
    assert source == "a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd"
    cohort = {case["id"]: case for case in cases[800:920]}
    bundle = [json.loads(line) for line in Path("runs/joint_evidence.jsonl").read_text(encoding="utf8").splitlines()]
    manifest = [json.loads(line) for line in Path("results/joint_manifest.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(cohort) == 120 and len(bundle) == len(manifest) == 240
    tokenizer = Tokens()
    seen = set()
    with Path("results/joint_evidence_audit.jsonl").open("w", encoding="utf8") as audit:
        for row, recorded in zip(bundle, manifest, strict=True):
            case = cohort[row["id"]]
            key = row["id"], row["method"]
            assert key not in seen and row["source"] == source and row["actual"] == count
            seen.add(key)
            assert all(row[k] == recorded[k] for k in recorded)
            assert row["question_hash"] == digest(case["q"]) and row["question"] == case["q"]
            assert [digest(text) for text in row["excerpts"]] == row["excerpt_hashes"]
            gold = {digest(text): text for text in case["gold"]}
            matched = [i for i, h in enumerate(row["ordered_passages"]) if h in gold]
            retained = [i for i in matched if normalize(gold[row["ordered_passages"][i]]) in normalize(row["excerpts"][i])]
            answer_excerpt = visible(" ".join(row["excerpts"]), case["refs"])
            answer_gold = visible(" ".join(case["gold"]), case["refs"])
            result = {
                "id": case["id"], "method": row["method"], "required": len(gold),
                "matched_support": len(matched), "fully_retained_support": len(retained),
                "answer_in_excerpts": answer_excerpt, "answer_in_gold": answer_gold,
            }
            print(json.dumps(result), file=audit)
    with Path("runs/joint_oracle_evidence.jsonl").open("w", encoding="utf8") as output:
        for case in cases[800:920]:
            for method in ("oracle_capped", "oracle_full"):
                passages = case["gold"]
                excerpts = [tokenizer.tok.decode(tokenizer.ids(text + "\n\n")[:180])
                            if method == "oracle_capped" else text for text in passages]
                row = {"id": case["id"], "question": case["q"], "question_hash": digest(case["q"]),
                       "source": source, "actual": count, "method": method,
                       "ordered_passages": [digest(text) for text in passages],
                       "excerpt_hashes": [digest(text) for text in excerpts], "excerpts": excerpts}
                print(json.dumps(row, ensure_ascii=False), file=output)
    print("Audited 240 frozen inputs and exported 240 gold-evidence controls.", flush=True)


if __name__ == "__main__":
    main()
