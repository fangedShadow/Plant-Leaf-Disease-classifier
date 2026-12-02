# AI use log

From the proposal's AI Use Plan:

> We used Claude to find candidate datasets and draft this proposal; we checked the dataset facts against their sources and edited the text. During the project we plan to use AI assistants (Claude, GitHub Copilot) for boilerplate code, debugging, and plotting. We will not use AI to choose experiments, interpret results, or write the analysis in the final report. We will note in the report where AI was used.

Add a row when AI-assisted work is committed. The final report's AI statement is written from this table.

| Date       | Who       | Tool        | What it was used for                                                                                                                                              | Files                                                                    | Human check                                                                                                                                                  |
| ---------- | --------- | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| (proposal) | Team      | Claude      | Finding candidate datasets, drafting the proposal                                                                                                                 | proposal PDF                                                             | Dataset facts checked against sources; text edited                                                                                                           |
| 2026-12-01 | Ariaan    | Claude Code | Generated the repository skeleton from the proposal: package layout, data/training/eval boilerplate, configs that transcribe the proposal's experiment list, docs | all initial files                                                        | TODO: each owner reviews their area before first use                                                                                                         |
| 2026-12-02 | Bhavpreet | Codex       | Data setup/debugging, local downloads and mask previews; consolidated download; replaced helpers/reports                                                         | `dataset_loader.py`, data readers, existing requirements and data docs | Existing tests, checks on downloaded data, and visual spot checks performed; team review of duplicate candidates, label ambiguity, and masks remains pending |

Not done with AI (keep it that way): choosing experiments (incl. the combined model), interpreting results, writing the analysis.
