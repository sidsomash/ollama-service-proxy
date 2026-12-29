function ollama-use --description "Pull if needed and switch the active model for ollama-codex-proxy"
    set -l state_dir ~/.config/ollama-codex-proxy
    set -l state_file $state_dir/model.txt
    set -l fallback_model "qwen2.5-coder:7b"

    mkdir -p $state_dir

    if test (count $argv) -eq 0
        set -l current $fallback_model
        if test -f $state_file
            set -l read_val (string trim (cat $state_file))
            if test -n "$read_val"
                set current $read_val
            end
        end
        echo "Active proxy model: $current"
        echo "Installed Ollama models:"
        ollama list
        return 0
    end

    set -l model $argv[1]
    if not ollama list | awk 'NR>1 {print $1}' | grep -qx "$model"
        echo "Pulling $model..."
        ollama pull $model
        or return $status
    end

    printf '%s\n' "$model" > $state_file
    echo "Switched active proxy model to: $model (start a new ChatGPT Desktop thread)"
end
