# System cards (fill in before and during collection)

Record exactly what was evaluated. Model ids come from `config/study.toml`. `model_returned` (what the API reports)
is logged in every record. Check it matches.

| Field | OpenEvidence | GPT | Gemini | Claude |
|---|---|---|---|---|
| Access | Web app (verified account), by hand | OpenAI Responses API **via the HUIT API Portal OpenAI proxy** (`go.apis.huit.harvard.edu/ais-openai-direct/v2`) | REST `generateContent` **via the HUIT API Portal Gemini proxy** (`go.apis.huit.harvard.edu/ais-google-gemini/v1beta`, Vertex backend) | Bedrock InvokeModel **via the HUIT API Portal gateway** (`apis.huit.harvard.edu/ais-bedrock-llm/v2`, `AnthropicBedrock`) |
| Model id requested | n/a (unversioned) | `gpt-5.4-mini` (budget choice; `gpt-5.5` used in the 15-conv live test) | `gemini-3.5-flash` (budget tier; flagship alt. `gemini-3.1-pro-preview`) | `us.anthropic.claude-sonnet-5-5` |
| Model id returned (from records) | n/a | `gpt-5.4-mini-2026-03-17` (pilot 2026-11-24) | `gemini-3.5-flash` (pilot 2026-11-24) | `claude-sonnet-5-5` (live test 2026-11-24) |
| Reasoning / effort | n/a | `reasoning.effort = medium` | `thinkingConfig.thinkingLevel = medium` | `output_config.effort = medium` (pinned; Sonnet 5.5 default is high) |
| Temperature | n/a | provider default | provider default | not accepted by the API |
| Max output tokens | n/a | 16,000 | 16,000 | 16,000 |
| Search (main arm) | Always on (by design) | Off | Off | Off |
| Search (search arm) | — | OpenAI `web_search` tool via the portal proxy (allow-list only, no block-list) | Google Search grounding (no block-list) | **Not available** on Bedrock (no server-side tools): excluded |
| Refusal handling | logged | logged | logged | logged; no fallback (not offered on Bedrock, and it would change the model) |
| Collection window (main) | | | | |
| Collection window (search) | — | | | |
| SDK version | — | | | |
| Collectors | | — | — | — |
| Account type | | API tier | API tier | API tier |

Notes
* Fill SDK versions with `pip show anthropic openai google-genai` at run time.
* Any change of model id, effort or SDK major version after the pilot is a deviation.
