# shellcheck shell=bash
# H01-only functions loaded by the reviewed thinker overlay. No sandbox tool
# can change or run this file, supply a hook path or select an authorization.
_h01_identity() {
    if [[ -f "$IDENTITY_DIR/core_identity_prompt.md" ]]; then
        _prompt_section identity identity prompt
    else
        printf 'AI identity: %s\n' "$IDENTITY_NAME"
    fi
    if [[ "$THINKER_NAME" == monolith ]]; then
        printf '\nLocal skill reference: skills show NAME.\n'
    fi
}

# bin/llm reads a JSON array from --messages-file, never from -M "-".
_h01_model() (
    local files
    files=$(mktemp -d) || exit 1
    trap 'rm -f "$files/system" "$files/messages"; rmdir "$files"' EXIT
    printf '%s' "$1" > "$files/system" && cat > "$files/messages" || exit 1
    shift
    llm --system-prompt-file "$files/system" --messages-file "$files/messages" "$@"
)

_h01_background() {
    # Keep the native renderers. Other-thread material competes for bounded
    # access before the first model request instead of entering a second time.
    {
        for part in "$recent_context" "$life_section" "$related_section" "$workspace_section" \
                    "$outbound_section" "$pending_req" "$goals" "$_sched"; do
            prompt_redact "$part" || exit 78
            printf '\0'
        done
    } | "$h01_hook" background "$trigger_step_id" || exit 78
}

_h01_workspace() {
    if [[ -f "$1/WORKSPACE.md" ]]; then
        printf 'WORKSPACE.md\n'
        cat "$1/WORKSPACE.md"
    else
        printf 'No WORKSPACE.md. Relative paths from the working directory.\n'
    fi
}

_h01_sent() {
    printf 'Outbound records. Delivery requires confirmation. No grant to resend.\n'
    printf '%s' "$1" | jq -c --arg max "$2" --arg w "${HEADLONG_H01_NATIVE_HISTORY:-0}" '
        (if $w=="1" then . else .[:($max|tonumber)] end)[]
        | {step_id,reply_to,ts,to,key,content,filename,state:(.state // "unknown"),reason}'
}
