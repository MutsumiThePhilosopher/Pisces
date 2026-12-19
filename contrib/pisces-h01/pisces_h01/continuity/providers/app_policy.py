"""Operator-owned Codex process options, fixed before a thread can see any content."""
from ...codec import require
from ... import codex_rpc

EXTRA = (
    "browser_use", "browser_use_external", "browser_use_full_cdp_access",
    "computer_use", "code_mode", "code_mode_host", "code_mode_prewarm", "js_repl",
    "daemon_auto_start", "daemon_updates", "hooks", "plugin_hooks", "remote_plugin",
    "in_app_local_automation", "skill_mcp_dependency_install", "apply_patch_freeform",
    "tool_suggest", "tool_search", "standalone_web_search", "request_permissions_tool",
    "unbounded_connection_retries", "config_tools", "multi_environment_mcp",
    "system_proxy_fallback", "mcp_connection_sharing", "in_app_chat",
)
DISABLED = (*codex_rpc.DISABLED, *EXTRA)
FLAGS = [*codex_rpc.FLAGS, *[arg for feature in EXTRA for arg in ("--disable",feature)],
         "-c", "allow_login_shell=false"]

EXPECTED = dict(approval_policy="never",sandbox_mode="read-only",web_search="disabled",
                project_doc_max_bytes=0,allow_login_shell=False)


def check_config(config):
    require(all(config.get(k)==v for k,v in EXPECTED.items()) and
            all(config.get("features",{}).get(k) is False for k in DISABLED)
            and not config.get("mcp_servers") and not config.get("notify"),"outer_policy")
