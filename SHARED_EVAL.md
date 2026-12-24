# Shared evaluation protocol and active runs

The MuSiQue indices refer to the deterministic hash order in musique_trial.prepare(), corpus SHA a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd.

- Rows 0â€“399 train the support ranker.
- Rows 400â€“799 were inspected in retrieval evaluation, including dense and binary fusion.
- Rows 800â€“919 are reserved for the four-policy Gemma reader experiment (Kaggle 53).
- Rows 920â€“1119 are reserved for the trained planner and annotated-plan diagnostic (Kaggle 52).
- Treat rows 0â€“1119 as development for joint memory and weight-pruning research. Reserve rows 1120 onward until a joint evaluation protocol is frozen.
- The proposed graph-propagation experiment uses only rows 0â€“799.
- Version 51 completed dense retrieval and its 400 rows are archived. Versions 52 and 53 completed successfully and their row-level outcomes are archived. Version 54 completed the graph-propagation experiment on rows 0â€“799 only. Version 55 is training on the separate train split and evaluates rows 400â€“799 only.

For future reader comparisons, record the ordered passage hashes, question IDs, method, evidence cap, lookup and generation latency, prompt length and cache size. Gold support identities and answers belong only to scoring code. Serialize passage selections before answer generation so different readers can consume exactly the same evidence. Compare the unpruned and pruned readers under the same prompts, retrieval and model settings.

The gold-free development evidence bundle is now generated locally at runs/joint_evidence.jsonl. It includes 120 questions, each paired under the linked and trained graph policies, with the actual four decoded excerpts and their hashes. The committed results/joint_manifest.jsonl contains only the ordered hashes, query hashes, counts and observed lookup times. Generate the bundle with python export_evidence.py. Readers must be compared on the same ordered excerpts and prompt, without using these 120 development questions as a final holdout.
