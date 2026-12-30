cat > "$HOME/run_executor.sh" << 'EOF'
#!/bin/zsh
cd "$HOME" || exit 1

PROJECT="$HOME/Documents/Projects/projects/multi-agent-planner-executor-orchestrator/Infinity_n8n"

cd "$PROJECT/workflow-executor" || { echo "Folder not found: $PROJECT/workflow-executor"; exit 1; }
source "$HOME/venvs/planner/bin/activate"

export PYTHONPATH="$PROJECT/shared:$PYTHONPATH"
export EXECUTOR_LLM_PROVIDER="lmstudio"
export EXECUTOR_LLM_BASE_URL="http://localhost:1234"
export EXECUTOR_LLM_MODEL="qwen/qwen3-8b"

exec python -m uvicorn executor.api:app --port 8002
EOF

chmod +x "$HOME/run_executor.sh"

cp "$HOME/run_executor.sh" "$HOME/Desktop/Start Executor.command"

chmod +x "$HOME/Desktop/Start Executor.command"

# ~/run_executor.sh