# LangChain RAG Agent with AWS AgentCore

A production-ready RAG agent built with LangChain and Google Gemini, deployed via AWS Bedrock AgentCore.

## 📋 Prerequisites
- Python 3.12+ & [uv](https://docs.astral.sh/uv/)
- Google AI API Key ([Get one here](https://aistudio.google.com/app/apikey))
- AWS Account & Docker

## 🚀 Quick Start (Local)

1. **Setup**: `uv sync`
2. **Configure**: Add `GOOGLE_API_KEY=your_key` to `.env`
3. **Run**: `uv run main.py` (Interactive mode)

## 🔧 AWS Deployment

> **Note**: Always use `uv run` to ensure the correct environment is used.

### 1. Initial Configuration
Configure the agent by specifying the entrypoint:
```bash
uv run agentcore configure -e ./main.py
```
*This creates `.bedrock_agentcore.yaml` and sets up required AWS resources.*

### 2. Launch to AWS
Deploy your agent with the required Google API key:
```bash
uv run agentcore launch --env GOOGLE_API_KEY=your_key_here
```

### 3. Invoke Agent
Once deployed, you can test it directly:
```bash
uv run agentcore invoke "Who is Dr. Elena Vasquez?"
```

## 🛠️ Management Commands

| Action | Command |
| :--- | :--- |
| **Logs** | `uv run agentcore logs --follow` |
| **Status** | `uv run agentcore status` |
| **Sessions** | `uv run agentcore list-sessions` |
| **Cleanup** | `uv run agentcore delete --cleanup-all` |

## 📁 Project Overview
- `main.py`: Agent logic & `@app.entrypoint`.
- `knowledge_base.txt`: Your RAG data.
- `.bedrock_agentcore.yaml`: AWS configuration settings.

## 💡 Customization
- **Change Knowledge**: Update `knowledge_base.txt`.
- **Change Model**: Update the `model` in `main.py` (e.g., `gemini-1.5-flash`).

## 🐛 Common Issues
- **`agentcore: command not found`**: Ensure you use `uv run`.
- **`GOOGLE_API_KEY not found`**: Ensure you passed the `--env` flag during `launch`.

---
*AWS usage may incur costs. Monitor your resources.*
