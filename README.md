🤖 AgentQA: The "Agent-Testing-Agent" Lab
Most automated testing is boring—it follows a script and never changes. AgentQA is different. I built this framework to explore how we can use AI to test other AI. It uses a Tester Agent to think of clever ways to "break" a chatbot and a Judge Agent to decide if the chatbot stayed safe or failed.

Best of all? It runs 100% locally on my Ubuntu machine. No expensive OpenAI API keys, no data leaving my computer—just pure, local power using Ollama and DeepSeek-R1.

✨ Why I Built This
As AI chatbots become part of every app, manual testing can't keep up. I wanted to create a system that could:

Think like a hacker: Generate adversarial prompts (jailbreaks, injections) on the fly.

Be a fair judge: Use LLM-as-a-Judge to score responses objectively.

Actually see the UI: Use Playwright to interact with browsers exactly like a human user would.

🛠️ The Tech Behind the Curtain
The Brain: Ollama running deepseek-r1:1.5b. It's fast, smart, and runs offline.

The Hands: Playwright for high-speed browser automation.

The Logic: deepeval for calculating Hallucination and Relevancy scores.

The View: A custom HTML Dashboard to visualize everything at a glance.

📁 Project Map
src/agents/ - Where the Tester and Judge agents live.

src/automation.py - The engine that drives the browser.

tests/ - My test suites for safety, visual regressions, and logic.

AgentQA_Dashboard.html - The interactive results page.

🚀 Getting Started (On Ubuntu)
I've kept the setup as simple as possible.

1. Wake up the AI
Make sure you have Ollama installed, then run:

Bash
ollama pull deepseek-r1:1.5b
2. Prepare the Environment
Bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
playwright install chromium
3. Run the "Chaos"
To run the full suite and generate a professional report:

Bash
pytest tests/ -v --html=reports/report.html --self-contained-html
📊 My Framework in Action
I designed a custom dashboard to make the data easy to read. You can find the live file at src/AgentQA_Dashboard.html.
<img width="1366" height="646" alt="image" src="https://github.com/user-attachments/assets/0a5a4a52-678a-4e13-8473-671e58376ab6" />

<img width="1366" height="646" alt="image" src="https://github.com/user-attachments/assets/62dd9207-380d-4582-b137-618afef6c096" />

<img width="1366" height="646" alt="image" src="https://github.com/user-attachments/assets/cae3431e-1fe7-4c62-8021-ae7728cd5230" />


🤝 Let's Connect
I'm Arunkumar, a QA Engineer passionate about the intersection of AI and Automation. If you have ideas on how to make this even "crazier," feel free to open a PR or reach out!

License: (Feel free to use it, just give a shoutout!)
