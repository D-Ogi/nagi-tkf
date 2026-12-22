# Third-Party Notices and Provenance

This repository is licensed under the PolyForm Noncommercial License 1.0.0 (`LICENSE.md`), except for the third-party derived example artifacts listed below, which retain their upstream license.

## `examples/openai-sac-atg.ntkf`

- **PROVENANCE:** Compiled from `openai/math` (`preprints/Simultaneous-adelic-comparison-and-arithmetic-tensor-geometry-December-14-2026/build/main.tex`, `README.md`, `lean/docs/385.md`, and cryptographic digest of `paper.pdf`), published December 14, 2026 under the **Apache License, Version 2.0** (`https://github.com/openai/math/blob/main/LICENSE`).
- **Upstream Copyright:** Copyright OpenAI.
- **Modifications:** Encoded into the binary `NAGI-TKF v1-rc1` (`SEMANTIC_TENSOR`) container format (`100.0%` non-whitespace source coverage, `0` unresolved cross-references, canonical `EROL` L2 edge roles, and verified `KOBJ`/`CERT` corpus anchors) using `src/nagi_tkf/latex_compiler.py`.
- **License Terms:** Licensed under the Apache License, Version 2.0 (the "License"); you may not use this artifact except in compliance with the License. A copy is in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and at <http://www.apache.org/licenses/LICENSE-2.0>. Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

## `examples/lean41.ntkf`

- **PROVENANCE:** Compiled from the `41` files `statements/*.lean`, `21` definition files of the project `14-l-function-zeros`, `NOTICE`, `LICENSE`, `VERIFICATION.md` and the file records of the readable edition of the Lean proofs by Levent Alpöge and others, edited by Andrew V. Sutherland, commit `d4095ece07abc1a29b3b774a14932f72dc158b13`, published under the **Apache License, Version 2.0**. The container gives the address of the source repository (`python tkf.py node examples/lean41.ntkf cite:Repo --text`).
- **Upstream Copyright:** Copyright 2026 Levent Alpöge (original source and statements). Copyright 2026 Andrew V. Sutherland (readable edition). All words of the `NOTICE` and `LICENSE` of the source are in the container, without their line layout (`python tkf.py node examples/lean41.ntkf artifact:README.md --text`).
- **Modifications:** The `41` statement files and the `21` definition files are unchanged: the tokens carry their exact bytes, and `python tkf.py export-exact examples/lean41.ntkf --out DIR` writes them. The selection, the descriptions in words, the summary records, the declaration nodes and the dependency edges are additions of this project. The proofs are not included.
- **License Terms:** Licensed under the Apache License, Version 2.0 (the "License"); you may not use this artifact except in compliance with the License. A copy is in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt) and at <http://www.apache.org/licenses/LICENSE-2.0>. Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
