# Shared evaluation protocol and active runs

The MuSiQue indices refer to the deterministic hash order in musique_trial.prepare(), corpus SHA a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd.

- Rows 0–399 train the support ranker.
- Rows 400–799 were inspected in retrieval evaluation, including dense and binary fusion.
- Rows 800–919 are reserved for the four-policy Gemma reader experiment (Kaggle 53).
- Rows 920–1119 are reserved for the trained planner and annotated-plan diagnostic (Kaggle 52).
- Treat rows 0–1119 as development for joint memory and weight-pruning research. Reserve rows 1120 onward until a joint evaluation protocol is frozen.
- The proposed graph-propagation experiment uses only rows 0–799.
- Versions 51–57 completed. Versions 54–57 use rows 400–799 for evaluation, with any development-set training confined to rows 0–399. Version 57 held the fixed feedback candidate pool constant and compared rankers with and without graph features. Version 53 remains the reader comparison on 800–919. The private pruning sweep uses a separate synthetic workload.

For future reader comparisons, record the ordered passage hashes, question IDs, method, evidence cap, lookup and generation latency, prompt length and cache size. Gold support identities and answers belong only to scoring code. Serialize passage selections before answer generation so different readers can consume exactly the same evidence. Compare the unpruned and pruned readers under the same prompts, retrieval and model settings.

The gold-free development evidence bundle is now generated locally at runs/joint_evidence.jsonl. It includes 120 questions, each paired under the linked and trained graph policies, with the actual four decoded excerpts and their hashes. The committed results/joint_manifest.jsonl contains only the ordered hashes, query hashes, counts and observed lookup times. Generate the bundle with python export_evidence.py. Readers must be compared on the same ordered excerpts and prompt, without using these 120 development questions as a final holdout.

## Frozen 800–919 evidence audit

The audit checks all 240 linked and graph rows against the committed manifest, question hashes and corpus hash. Linked retrieved every supporting passage for 21/120 questions, and graph did so for 23/120. After the 180-Gemma-token cap, all supporting text survived in 16/120 and 17/120 respectively. Across matched supporting passages, the full normalized text survived in 126/145 for linked and 131/158 for graph. Exact answer aliases appeared in any exported excerpt for 44/120 linked and 48/120 graph questions. Answer matching uses normalized string containment and does not establish whether a passage provides sufficient reasoning context.

The previous Gemma reader answered 6/21 linked and 8/23 graph questions exactly when all supporting passages were retrieved. It answered 1/99 linked and 3/97 graph questions exactly when at least one support was absent. These are descriptive development-set counts and do not prove a causal effect.

Run `python audit_joint_evidence.py` to regenerate the committed audit and local `runs/joint_oracle_evidence.jsonl`. The latter contains 120 questions in both capped and full-gold variants, with the same IDs, source hash, ordered passage hashes and excerpt hashes. It carries no answer aliases or support labels, but its gold-selected passages make it an oracle diagnostic, not a deployable retrieval policy. The full variant may have more reader input tokens. Use the same reader, prompt, generation settings and scoring as the frozen bundle, and report measured input tokens and latency. This export has not yet been run through a reader.

[Audit code](audit_joint_evidence.py) · [Per-question audit](results/joint_evidence_audit.jsonl)
