# Autonomous Agentic AI Framework with Azure OpenAI ??

This repository contains two functional implementations of an **Agentic AI Chatbot** using the **ReAct (Reason + Act)** pattern. Equipped with specialized tools, the agent autonomously decides whether to answer a user's question using its internal knowledge or by executing code to fetch real-time global data.

## ?? Architectural Overview
Both scripts initialize an autonomous conversation loop capable of dynamic routing across **four tools**:
1. **Live Weather API**: Fetches real-time temperature and humidity via open-source coordinates.
2. **Historical Weather API**: Looks up historical or forecast metrics for any precise date (`YYYY-MM-DD`).
3. **Google Search API**: Performs live web queries for current events, news, or broad facts.
4. **Math Calculator**: Safely executes mathematical equations using a constrained evaluation loop.

---

## ?? Prerequisites & Installation

### 1. Python Environment
This project requires **Python 3.8 or higher**. Ensure your active terminal environment is updated.

### 2. Required Packages
Install the required ecosystem libraries directly via `pip`:

```bash
pip install openai langchain langchain-openai requests python-dotenv
```

### 3. Environment Configuration (`.env`)
Create a file named `.env` in the root directory of your project and populate it with your infrastructure credentials:

```env
# Azure OpenAI Credentials
AZURE_OPENAI_ENDPOINT="https://azure.com"
AZURE_OPENAI_API_KEY="your-actual-api-key-here"
AZURE_OPENAI_DEPLOYMENT_NAME="your-gpt-4o-deployment-name"

# Google Custom Search Credentials (Required for the Google Search tool)
GOOGLE_API_KEY="your-google-developer-key"
GOOGLE_CSE_ID="your-custom-search-engine-id"
```

---

## ??? Project Structure & Execution

The repository features two unique orchestration architectures:

### 1. Raw Python Implementation (`agent.py`)
A transparent, from-scratch implementation where state arrays, short-term conversational context tracking, and raw model-level tool routing JSON metrics are handled manually via loop states.

**Run the script:**
```bash
python agent.py
```

### 2. LangChain Framework Implementation (`langchain_agent.py`)
An abstraction-layer upgrade migrating the architecture to the enterprise **LangChain** ecosystem. It wraps the pipeline natively using `AzureChatOpenAI`, the `@tool` schema decorator, and automated routing via `AgentExecutor`.

**Run the script:**
```bash
python langchain_agent.py
```

---

## ?? Test Conversational Sequences

Once booted, interact with the agent using these explicit routing prompts to watch it navigate its tools autonomously:

* **Math calculator routing:**  
  * *You:* `What is 15424 divided by 4?`
* **Live weather routing:**  
  * *You:* `Should I wear a jacket in Tokyo right now?`
* **Historical weather routing:**  
  * *You:* `What was the weather like in New York on Christmas Day 2022?`
* **Google Search routing:**  
  * *You:* `Who won the latest Formula 1 Grand Prix?`
* **Context preservation / Short-term memory test:**  
  * *You:* `How is the weather in London?`  
  * *You:* `What should I pack if I travel there tomorrow?` *(Agent remembers "there" is London)*
* **Exit the platform:**  
  * *You:* `goodbye`

---

## ?? License
This project is open-source and available under the MIT License.
