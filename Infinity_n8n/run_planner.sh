cat > "$HOME/run_planner.sh" << 'EOF'
#!/bin/zsh
cd "$HOME" || exit 1

PROJECT="$HOME/Documents/Projects/projects/multi-agent-planner-executor-orchestrator/Infinity_n8n"

cd "$PROJECT/workflow-planner" || { echo "Folder not found: $PROJECT/workflow-planner"; exit 1; }
source "$HOME/venvs/planner/bin/activate"

export PYTHONPATH="$PROJECT/shared:$PYTHONPATH"
export PLANNER_LLM_PROVIDER="lmstudio"
export PLANNER_LLM_BASE_URL="http://localhost:1234"
export PLANNER_MODEL="qwen/qwen3-8b"

exec python -m planner
EOF
chmod +x "$HOME/run_planner.sh"
cp "$HOME/run_planner.sh" "$HOME/Desktop/Start Planner.command"
chmod +x "$HOME/Desktop/Start Planner.command"
grep PROJECT= "$HOME/run_planner.sh"

# ~/run_planner.sh