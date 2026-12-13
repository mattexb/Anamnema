"""Start deadline-bound tool advice without loading unrelated CLI workflows."""

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    words = sys.argv[1:] if argv is None else argv
    if words[:1] != ["action-hook"]:
        from anamnema.cli import main as full_cli

        return full_cli(words)

    from anamnema.action_hook import add_action_hook, run_action_hook
    from anamnema.installed import complete
    from anamnema.setup_config import SetupError
    from anamnema.usage_cli import hook_bound, timed_hook

    parser = argparse.ArgumentParser(prog="anamnema action-hook")
    add_action_hook(parser)
    args = parser.parse_args(words[1:])
    args.command = "action-hook"
    try:
        complete(args)
        answer = timed_hook(args, "pre-tool", run_action_hook, sys.stdin, hook_bound(args))
        print(json.dumps(answer))
        return 0
    except KeyboardInterrupt:
        print(
            json.dumps({"error": "action-hook cancelled; verified work, if any, is retained"}),
            file=sys.stderr,
        )
        return 130
    except SetupError as exc:
        from anamnema.native_judge import safe_details

        print(json.dumps({"error": str(exc), "details": safe_details(exc)}), file=sys.stderr)
        return 2
