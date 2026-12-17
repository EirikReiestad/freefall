# Latent signals: show what the model "feels", not what it says

Status: idea / planning. Branch: `feature/latent-signals`.

## Goal

Add a small indicator (a "blob") in a corner of the screen that shows
information about the model's **internal state**, read from its activations
(latent space), independent of the text it outputs. Examples:

- a "mood" or concept colour (which concepts are active right now),
- how sure the model is before it acts (e.g. before a click),
- warning signals (refusal, deception-like, trigger/backdoor-like features).

The user chooses which signals drive the blob. The main source is a
**sparse autoencoder (SAE)**: we train (or load) an SAE, label its features as
concepts, and the user picks which concepts to watch and how strongly each is
active.

## Hard constraint

Activations are only available for **open-weight models we run ourselves**.
OpenAI, Anthropic, Gemini, OpenRouter etc. return only text, and so do the
current local paths (`ollama:` / `lmstudio:` / `vllm:` go through
`providers/openai_compatible.py` over HTTP).

So the feature needs a new local backend that owns the forward pass. For every
other provider the blob shows "no latent access", never a fake signal derived
from the output text.

## How Freefall is put together (relevant parts)

- **Python brain** (`src/freefall/`): providers stream text deltas
  (`providers/base.py`, registry in `providers/__init__.py`, `vendor:model` specs).
  The planner model plans; a separate decider (`decide/`) makes fast judgments.
- **Protocol** (`protocol/freefall-protocol.v1.json`): one WebSocket per session,
  JSON envelopes `{type, id, session, ts, data}`, `additionalProperties: false`,
  checked by tests on both sides. Clients announce `capabilities`
  (`server/session.py`).
- **macOS client** (`app/Sources/`, Swift): overlay / companion UI, settings
  (`FreefallApp/SettingsView.swift`, `FreefallCore/Companion.swift`).

## Plan

### 1. Local backend with activation access (brain)

- New provider, e.g. `latent:<hf-model-id>` (`providers/latent.py`), that runs
  the model in-process (PyTorch/transformers on MPS, or MLX) and streams text
  like any other provider.
- Forward hooks on the residual stream at one or a few chosen layers
  (middle layers first).
- Optional dependency group (`pip install freefall[latent]`) so torch is not
  pulled into the default install.
- Alternative if in-process is too heavy: a sidecar server that serves an
  OpenAI-compatible stream plus a side channel with activation readings.
- Start with a model that has public SAEs: Gemma 2/3 (Gemma Scope) or
  Llama 3.1 8B (Llama Scope). Check that it can actually plan Freefall tasks
  well enough to be usable (screen understanding may need a VLM; if so, check
  SAE availability for a vision-language model, or put the probe on a
  text-only planner step).

### 2. Probes: the pluggable signal sources

Interface sketch:

```python
class Probe(Protocol):
    id: str
    layer: int
    def score(self, hidden: Tensor) -> dict[str, float]: ...
```

Planned probe types:

- **SAE concepts**: encode hidden state with the SAE, report the activation of
  the selected features. Pretrained SAEs first, our own trained SAEs later.
- **Linear probes**: supervised directions (uncertainty/hedging, refusal,
  sentiment, deception-like, trigger-like). Cheap, easy to train from our data.
- **Confidence probe**: predicts from hidden states whether the next action /
  answer is correct (semantic-entropy-probe style), as an output-free "how sure"
  signal.

### 3. Concept library

- A registry file (YAML/JSON) per model: probe/feature id, layer, label,
  colour, threshold, normalisation (running mean/std or max over a calibration
  set), plus a few top-activating examples per SAE feature so labels can be
  checked.
- Users save "moods": named sets of concepts that drive the blob.
- Tooling to train an SAE on activations collected from Freefall sessions
  (local only) and to label features (auto-interp or by hand).

### 4. Protocol

- New brain-to-client event, e.g. `latent`:
  `{ step, token_index, readings: [{concept, value}], source }`,
  throttled to ~10–20 Hz and smoothed (EMA) on the brain side.
- New client capability `latent`; the brain only sends readings when the client
  asks for them.
- Update `protocol/freefall-protocol.v1.json` and the spec tests on both sides.

### 5. The blob (macOS client)

- Small always-on-top view in a corner (or attached to the companion).
- Colour = dominant selected concept, brightness/size = strength, slow pulse =
  change over time. Grey with a tooltip when the model has no latent access.
- Hover: top-k active concepts with values. Click: panel to pick concepts /
  probes / moods.
- Settings in `SettingsView.swift`, stored in `CompanionSettings`.
- Bonus: a "confidence before acting" ring shown around the target the agent
  is about to click.

### 6. Evaluation

- Does the signal mean anything? Check probes against held-out labels and
  check SAE labels against top-activating examples.
- Does it help the user? E.g. does a low-confidence signal predict failed or
  wrong actions in `benchmarks/`?
- Overhead: tokens/s with and without hooks + SAE.

## TODO

- [ ] Pick the first model (planner quality on Freefall tasks vs. SAE availability)
- [ ] Prototype `providers/latent.py`: local generation + residual hook, streaming text
- [ ] Load a pretrained SAE, print the top active features per step in the brain log
- [ ] Define the `Probe` interface and the concept registry format
- [ ] Add the `latent` event + capability to the protocol and spec tests
- [ ] Blob view in the macOS client, driven by the `latent` event
- [ ] Concept / mood picker in Settings
- [ ] Linear probes: uncertainty, refusal, trigger-like
- [ ] Confidence probe trained on benchmark successes and failures
- [ ] Pipeline to collect activations and train our own SAE
- [ ] Evaluation: signal validity, usefulness, overhead

## Open questions

- In-process provider or sidecar server?
- Which step to probe: the planner only, or also the decider (the decider makes
  the quick "is this safe" calls, so a confidence signal there may matter most)?
- Text-only planner vs. VLM: where do public SAEs exist?
- How to present uncertain feature labels honestly in the UI?
