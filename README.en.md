# Research Experiment Agent

[简体中文](README.md) · [Evidence](eval/reports/README.md) · [Paired experiments](eval/paired/README.md) · [Diagnostic programming](eval/openlab/README.md)

REA runs machine learning experiments through a tool-calling agent. It tracks jobs in SQLite, resumes interrupted runs from checkpoints and ranks models using validation files. The example task is heart-rate estimation from pulse waveforms on [BIDMC](https://physionet.org/content/bidmc/1.0.0/).

## Replay a decision in 30 seconds

From the source root, use Python 3.10+ with the standard library. No API key, data download or GPU is needed.

```sh
python -m eval.openlab.replay 163 stack code
python -m eval.openlab.replay 163 stack both
python scripts/verify_results.py
```

Both runs started at **12.223 bpm** on the later validation windows. The code-only agent kept the polarity correction and reached **3.069**. The agent with an explicit hypothesis ledger dropped it and reached **8.467**. Each row shows a complete proposed intervention and the earlier error used to select it. The final score uses later windows. The replay omits participant identifiers, individual errors and free text. The script recomputes summary statistics from saved scores.

## How a run survives interruption

```mermaid
flowchart LR
  CLI --> Loop[Agent loop]
  API --> Queue[Approval and serial queue] --> Loop
  Loop <--> Model
  Loop --> Tools[Validated calls]
  Tools --> Runtime
  Runtime <--> DB[(SQLite)]
  Runtime --> Worker[Local training]
  Worker --> Files[Validation files]
  Files --> Report[Verified ranking]
  Files --> Docker[Optional isolated analysis] --> Tools
```

The runtime records the job before launching a worker. A repeated call with the same identity reuses the recorded job. Recovery checks process identity and checkpoint availability. A missing checkpoint or divergence can leave a failed job. The formal report reads validation artifacts independently of the model draft.

## What improved?

| Evaluation | Observation | Scope |
| --- | --- | --- |
| Runtime | Duplicate launches fell from 20 to 0 after lost replies. Checkpoint recoveries rose from 0 to 20. | 20 simulated trials per scenario and version |
| P0 search | Full feedback 3.346 vs TPE 3.293 and random expectation 3.306 | Best validation MAE, 5 seeds, 5 choices each |
| P1 diagnosis | Full observations 21/30 vs scalar 9/30 and specialist rules 25/30 | Exact action matches |
| P2 interaction | Sequential 4.585 vs batch 6.369 and greedy 3.749 | Later MAE, 40 cases, 225,257 vs 40,262 model tokens |
| P3 revised | Standard 4.490, ledger 5.193, code 4.810, both 5.369, rule 4.249 | Later MAE, 24 cases |

MAE is mean absolute error in beats per minute, lower is better. Interactive probes helped in P2, with more valid probes and higher cost. Simple rules remained competitive throughout. P2 and P3 use dedicated evaluation loops, controlled perturbations and matched references from the same validation participants. The two P3 rounds share cases. The single held-out score of 2.7035 bpm belongs to one earlier selected model only.

## Install and run locally

Use a fresh virtual environment, preferably Python 3.11. Select a compatible PyTorch build for your platform.

```sh
python -m pip install -e ".[ml,api,eval,dev]"
python -m pytest -q
python -m eval.run_benchmark
```

For real training, review the [dataset terms and citation](https://physionet.org/content/bidmc/1.0.0/), then download and generate a local split.

```sh
python scripts/download_bidmc.py
python -m worker.split_bidmc
python scripts/check_env.py
```

Copy .env.example to .env locally. Set an authorized endpoint, model with tool calling and API key. The next command can incur charges and sends the goal and tool observations to that endpoint. Use a fresh session ID.

```sh
python -m exp_agent.cli run --session-id demo01 --goal "Train one baseline and report validation MAE" --max-experiments 1
python -m exp_agent.cli status --session-id demo01
```

Keep the API on a trusted local machine with one worker. It has no account authentication. Keep raw data, local splits, checkpoints, traces and credentials private. Sequential aliases remain linkable. See [operating boundaries](SECURITY.md) before connecting a model or enabling Docker. The independent test evaluator is reserved for a locked model.

## Attribution

BIDMC PPG and Respiration Dataset v1.0.0, Pimentel et al. See the [dataset page](https://physionet.org/content/bidmc/1.0.0/) and [design references](docs/DECISIONS.md). This snapshot contains source and reduced evaluation records. Dataset files and model weights are excluded.

Dataset credit · Marco Pimentel, Alistair Johnson, Peter Charlton and David Clifton, [BIDMC PPG and Respiration Dataset v1.0.0](https://physionet.org/content/bidmc/1.0.0/), PhysioNet, Open Data Commons Attribution License v1.0. [Associated paper](https://doi.org/10.1109/TBME.2016.2613124).

## License

Project code © 2026 iur33 · [MIT License](LICENSE). Dataset terms are listed above.
