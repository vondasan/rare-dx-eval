# Compute and model-access options (reviewed 2026-11-24)

This project needs **programmatic API access** to Claude, GPT and Gemini: about 3,000 scripted, partly multi-turn
calls, some with web search. It needs no GPU and very little compute; the whole analysis runs on a laptop in seconds.
The bottleneck is API access and billing, not compute.

Course-provided list (AIM 1): HMS O2, HUIT Claude, Google Cloud, Google Colab, Microsoft Azure (students), HUIT AI
Sandbox. Several HUIT pages block automated reading (HTTP 403). Their content below comes from search snippets and
secondary Harvard pages; confirm it when signed in.

## VERIFIED 2026-11-24 with our HUIT API Portal key (app `CS2822R-Fall-2026-vedant-sandhu-ves962`)
One key covers three portal products, **each with its own $300/month quota**:

| Product | Base URL | Status | Quota endpoint |
|---|---|---|---|
| AWS Bedrock (Claude) | `https://apis.huit.harvard.edu/ais-bedrock-llm/v2` | ✅ `us.anthropic.claude-sonnet-5-5` (InvokeModel and Converse) | `go.apis.huit.harvard.edu/ais-bedrock-llm/apigee/quota` |
| OpenAI proxy v2 (native OpenAI API) | `https://go.apis.huit.harvard.edu/ais-openai-direct/v2` | ✅ 105 models incl. `gpt-5.5`, `gpt-5.6-sol/terra/luna`, `gpt-5.4`, `o3`; Responses API, `previous_response_id`, `web_search` tool all work (v1 path retired, returns 410) | `.../ais-openai-direct/v2/apigee/quota` |
| Google Gemini proxy | `https://go.apis.huit.harvard.edu/ais-google-gemini/v1beta/models/<model>:generateContent` | ✅ `gemini-3.1-pro-preview`, `gemini-2.5-pro`, `gemini-2.5-flash` (Vertex backend) | `.../ais-google-gemini/apigee/quota` |
| GPT on **Bedrock** | same Bedrock gateway | ❌ GPT-5.6: "data retention mode 'none' is not available for this model"; GPT-5.4/5.5: "not enabled on Harvard's Bedrock account" (email apihelp@harvard.edu); only `openai.gpt-oss-120b-1:0` works | — |

Notes: the gateway firewall returns 403 for Python's default `urllib` User-Agent (the SDKs are fine; our helpers set
`User-Agent: raredx/0.1`). Auth everywhere is `Authorization: Bearer <HUIT_API_KEY>`.

## Verdict per resource

| Resource | What it is | Useful for this project? | How we use it |
|---|---|---|---|
| **HUIT API Portal → AWS Bedrock** (behind "HUIT Claude" for programmatic use) | API gateway `https://apis.huit.harvard.edu/ais-bedrock-llm/v2`; register an app at portal.apis.huit.harvard.edu and enable "AI Services – AWS Bedrock API"; the key is sent as `Authorization: Bearer`; Bedrock model ids (e.g. `us.anthropic.claude-opus-4-5-20251101-v1:0`); monthly $ cap set at registration; quota endpoint `go.apis.huit.harvard.edu/ais-bedrock-llm/apigee/quota` | **Yes, the Claude route.** The same portal also lists a **Google Gemini API** and an **OpenAI Direct API**, so one portal app could cover all three models | Implemented: `provider = "anthropic_bedrock"` + `HUIT_BEDROCK_BASE_URL` → `AnthropicBedrock` client against the gateway. `00_check_api.py --quota` shows the remaining budget |
| **HUIT Claude** (chat license) | Claude chat for eligible schools; **"API keys not included"**; programmatic use goes through the API Portal (row above). HMS students get one AI tool after AI training | Chat only | Optional: sanity-check prompts by hand. Not used for data collection |
| **HUIT AI Sandbox** | Walled-off chat UI with OpenAI, Anthropic, Google and Meta models; Level ≤ 3 data; HMS: faculty/staff, students "as part of courses"; **no API** | No (no API) | Optional manual spot checks; prompt piloting |
| **HMS IT Azure OpenAI** (not on the course list) | Project-specific Azure OpenAI resource; HMS IT lists eligibility as Quad faculty/staff with Level-4 projects | **GPT route, if HMS IT grants it** | Implemented: GPT via the Azure v1 Responses API (deployment name as model); web search supported |
| **Microsoft Azure for Students** | $100 credit for 12 months, no card, one account per person, full-time students | **Weak.** Community reports describe Azure OpenAI quota on student subscriptions as ~1K tokens/min, with o-series/newer models at 0 and quota requests needed; frontier GPT-5.x reasoning models are unlikely to be available | Last-resort GPT fallback only; verify quota in the portal before relying on it |
| **Google Cloud** (cs231n guide) | Stanford CS231N GPU-VM tutorial (2021). Its $50 coupons need a Stanford email (**not available to us**); GCP's general new-account free trial ($300 in that text) | Partly: a new GCP trial could pay for **Gemini on Vertex AI** | Possible Gemini route if the API Portal/AI Studio don't work; GPU parts irrelevant |
| **Google Colab** | Hosted notebooks; idle/12 h timeouts; built-in `google.colab.ai` gives free Gemini **Flash-tier** models without a key (Pro models need a paid plan; no tool calling) | No for the study (Flash ≠ frontier Pro model; timeouts break long runs) | Could host the pipeline for a teammate without Python, using an API key |
| **Gemini API via Google AI Studio** (not on list) | Free tier (~1,000 requests/day per a Google page) plus paid tier | **Yes, the simplest Gemini route** | `GEMINI_API_KEY`; ~1,100 Gemini calls fit in 1–2 days of free quota. Check the free-tier data-use terms (our data are public case reports, Level 1) |
| **HMS O2** | Slurm HPC cluster; needs an HMS ID and a **sponsoring PI**; free for HMS Basic/Social Science departments; "AI Tools for O2" pages say non-Sandbox AI tools are for Level 1 data only | **Not needed** (no heavy compute); external-API egress from compute nodes is undocumented | Skip. A laptop is sufficient |

## Recommended setup
1. **Claude** → HUIT API Portal Bedrock app (`HUIT_API_KEY`, `HUIT_BEDROCK_BASE_URL`). Set the model in
   `config/study.toml` to the newest Opus id the portal lists, and record it in `docs/SYSTEMS.md`. If the portal's newest
   Opus is not Opus 5.5, update PLAN §2.2 and log a deviation.
2. **GPT** → HMS IT Azure OpenAI if granted. If not → the **same API Portal app** with "OpenAI Direct API" enabled
   (`OPENAI_API_KEY` + the portal's OpenAI base URL; the client already supports this through `api_key_env`/`base_url_env`).
3. **Gemini** → Google AI Studio key, or the API Portal's Gemini API.
4. Run everything from a laptop: `python scripts/00_check_api.py`, then the pilot.

## Budget guard
The portal app has a monthly $ cap. Measure the cost per conversation on the pilot (`usage` is logged per turn). The
main Claude arm (900 conversations) should cost on the order of tens of dollars at Opus pricing; set the cap at ≥ 2×
the estimate. Check `00_check_api.py --quota` before each large run.

## Questions to send the course staff / HMS IT
1. **Billing:** can the course (or a PI) provide a HUIT billing number / 33-digit budget code so we can register an
   API Portal app (Bedrock for Claude; ideally also OpenAI Direct and Gemini)? What monthly cap is acceptable?
2. **HMS Azure OpenAI:** are students in this course eligible (HMS IT lists Quad faculty/staff with Level-4 projects)?
   If yes, can a resource with a GPT-5.x deployment and web search enabled be provisioned this week?
3. **Model availability:** which Claude model ids does the HUIT Bedrock gateway expose (is Opus 5.5 available)? Is
   prompt-level data retention/logging on the gateway relevant for us (public data only)?
4. **OpenEvidence:** can the course help find a verified clinician/MD-student account holder to collect ~900 prompts?

## Sources
- HUIT Claude: https://www.huit.harvard.edu/claude · https://www.huit.harvard.edu/anthropic-claude
- HUIT AI Sandbox: https://huit.harvard.edu/ai-sandbox · HMS: https://it.hms.harvard.edu/service/harvard-ai-sandbox
- HUIT AI APIs: https://www.huit.harvard.edu/ai-developer-tools · https://www.huit.harvard.edu/news/new-ai-api-offerings-available-through-harvards-api-portal
- API Portal Bedrock setup (HDSI/FAS workshop guide): https://astrostubbs.github.io/GenAI-for-Scholarship/setting-up-claude-code.html
- HMS AI tools: https://it.hms.harvard.edu/service/ai-tools · https://it.hms.harvard.edu/service/claude · https://it.hms.harvard.edu/service/azure-ai
- HMS O2: https://harvardmed.atlassian.net/wiki/spaces/O2/overview · AI tools on O2: https://harvardmed.atlassian.net/wiki/spaces/O2/pages/4928700417
- Google Cloud guide: https://github.com/cs231n/gcloud · Colab AI: https://medium.com/google-colab/introducing-google-colab-ai-the-easiest-way-to-use-generative-ai-in-colab-no-setup-required-eee01230e0cf · Gemini free tier: https://cloud.google.com/use-cases/free-ai-tools
- Azure for Students: https://azure.microsoft.com/en-us/free/students · student Azure OpenAI quota (community Q&A): https://learn.microsoft.com/en-us/answers/questions/2183197/azure-openai-with-azure-for-students
