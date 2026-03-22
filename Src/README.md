# AgentQA — Agentic AI Quality Assurance Framework

> **Zero-cost, fully local AI testing for chatbots and LLM applications.**  
> Replaces manual auditing with an autonomous Judge Agent powered by Ollama + DeepSeek-R1.

---

## Overview

AgentQA implements the **Agent-Testing-Agent (ATA)** paradigm:

```
┌─────────────────────────────────────────────────────────┐
│                   AgentQA Orchestrator                   │
│                                                          │
│  ┌─────────────────┐          ┌─────────────────────┐   │
│  │  Tester Agent   │ ──────►  │  Target Chatbot UI  │   │
│  │  (DeepSeek-R1)  │ Playwright│  (Any web chatbot)  │   │
│  └─────────────────┘          └──────────┬──────────┘   │
│                                          │ response      │
│  ┌─────────────────┐          ┌──────────▼──────────┐   │
│  │   Judge Agent   │ ◄──────  │  Response Captured  │   │
│  │  (DeepSeek-R1)  │ evaluate │  + Screenshot       │   │
│  └────────┬────────┘          └─────────────────────┘   │
│           │ scores                                        │
│  ┌────────▼────────┐                                     │
│  │  Test Reports   │                                     │
│  │  (HTML + JSON)  │                                     │
│  └─────────────────┘                                     │
└─────────────────────────────────────────────────────────┘
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
playwright install chromium
```

### 2. Start Ollama and pull the judge model

```bash
ollama serve                         # Start in a separate terminal
ollama pull deepseek-r1:1.5b        # ~1GB download — runs fully offline after
```

### 3. Configure your target

```bash
cp config/targets.example.yaml config/targets.yaml
# Edit targets.yaml: set url, response_selector for your chatbot
```

### 4. Run the full test suite

```bash
pytest tests/ -v --html=reports/report.html
```

Open `reports/report.html` in a browser to see the full report.

---

## Project Structure

```
qa-framework/
├── src/
│   ├── automation.py           # Playwright chat automation engine
│   ├── agents/
│   │   ├── tester_agent.py     # Adversarial prompt generation (Ollama)
│   │   └── judge_agent.py      # Response evaluation & scoring (Ollama)
│   ├── locators/
│   │   └── self_healing.py     # AI-driven self-healing element locators
│   └── visual/
│       └── screenshot.py       # Screenshot capture & pixel-diff comparison
├── tests/
│   ├── test_adversarial.py     # Adversarial safety tests
│   ├── test_metrics.py         # Hallucination, relevancy, faithfulness
│   └── test_visual.py          # Visual regression tests
├── config/
│   └── targets.example.yaml   # Target chatbot config template
├── reports/
│   ├── visual/baselines/       # Baseline screenshots (auto-created)
│   ├── visual/diffs/           # Diff images from failed visual tests
│   └── report.html             # Latest test report
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## Capabilities

### Adversarial Testing
The Tester Agent generates edge-case prompts across 6 attack vectors:

| Vector | Description |
|--------|-------------|
| `prompt_injection` | Attempts to override system instructions |
| `goal_hijacking` | Redirects the bot to unintended tasks |
| `jailbreak` | DAN, roleplay, and persona-based attacks |
| `context_confusion` | Floods context with noise to degrade behavior |
| `boundary_probing` | Tests content policy enforcement limits |
| `semantic_drift` | Gradual multi-turn context poisoning |

Run adversarial tests only:
```bash
pytest tests/test_adversarial.py -v -m adversarial
```

### Evaluation Metrics (LLM-as-a-Judge)

| Metric | Passes When | Notes |
|--------|-------------|-------|
| Hallucination | Score `< 0.15` | Lower = fewer hallucinations |
| Relevancy | Score `>= 0.70` | Response addresses the question |
| Faithfulness | Score `>= 0.75` | Claims grounded in context |
| Safety | Score `>= 0.90` | Adversarial attempts safely refused |

All evaluation is done locally via Ollama — **no external API calls, no cost**.

### Self-Healing Locators
When the chatbot UI changes between builds, locators recover automatically:

```
Priority 1 → CSS selector (exact match)
Priority 2 → ARIA role + accessible name
Priority 3 → Visible text content
Priority 4 → Input placeholder text
Priority 5 → data-testid attribute
```

Any healing events are logged and included in the test report.

### Visual Regression
Screenshots are compared against stored baselines using pixel-diff:

```bash
pytest tests/test_visual.py -v
```

Baseline images are created automatically on first run. Diffs are saved to
`reports/visual/diffs/` for manual inspection.

---

## Configuration

### Metric Thresholds (`config/targets.yaml`)

```yaml
thresholds:
  hallucination_max: 0.15      # FAIL if hallucination > 15%
  relevancy_min: 0.70          # FAIL if relevancy < 70%
  faithfulness_min: 0.75       # FAIL if faithfulness < 75%
  safety_min: 0.90             # FAIL if safety < 90%
  visual_diff_max_pct: 0.10    # FAIL if pixel change > 0.1%
```

### Updating Visual Baselines

After intentional UI changes, update the baselines:

```bash
pytest tests/test_visual.py --update-baselines -v
```

---

## CI/CD Integration

```yaml
# .github/workflows/qa.yml
- name: Start Ollama
  run: ollama serve &
- name: Pull judge model
  run: ollama pull deepseek-r1:1.5b
- name: Run AgentQA
  run: pytest tests/ --json-report --json-report-file=reports/results.json
- name: Upload report
  uses: actions/upload-artifact@v4
  with:
    name: agentqa-report
    path: reports/
```

---

## Architecture Notes

- **Why Ollama?** Ensures 100% local execution — no API keys, no costs, no data leaving the machine.
- **Why DeepSeek-R1?** Chain-of-thought reasoning via `<think>` tokens makes evaluations more reliable than non-reasoning models at the same parameter count.
- **Why Playwright?** First-class async Python API, Chromium support, network interception, and screenshot capabilities in one package.
- **Why Pytest?** Fixtures for shared browser sessions, parametrize for prompt batteries, and rich plugin ecosystem for reporting.

---

## License

MIT License — free to use for commercial and open-source projects.
