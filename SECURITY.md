# Data and execution boundaries

- Start with the offline examples. They read reduced JSON records. Local replay with `--local` may print private model text and per-group observations.
- Use the default split command on a fresh download. It groups records before assignment and uses order-preserving aliases. Record numbers still link to the source. Keep the split and all generated files local. Old manifests retain original identifiers.
- The configured model provider receives prompts and tool observations, which can include group-level errors and log excerpts. Use only data and endpoints approved for the task. Keep keys in the local environment. Inspect logs and exports before sharing.
- Bind FastAPI to loopback on a trusted host. The queue serializes work within a single server process. It provides neither authentication nor GPU isolation.
- Local training runs trusted project code. Docker analysis has separate resource and network restrictions. The P3 numeric interpreter supports a limited set of operations. Treat generated files and outputs as untrusted. Only load checkpoints you trust.
- For a private report, use a private channel agreed with the maintainer. Omit secrets, patient information and raw traces from issue descriptions.
