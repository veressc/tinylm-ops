"""Command-line entry point for the local TinyLM workflow."""

import argparse
import json

from .records import CHANNELS, CHECKS, OWNERS, prompt
from .registry import Registry


def main():
    parser = argparse.ArgumentParser(prog="python -m tinylm")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="Train, register and release the default model")
    train = commands.add_parser("train", help="Register a candidate without releasing it")
    train.add_argument("--seed", type=int, default=7)
    train.add_argument("--epochs", type=int, default=16)
    commands.add_parser("promote", help="Validate and release a candidate").add_argument("version")
    commands.add_parser("rollback", help="Restore the previous release")
    commands.add_parser("evaluate", help="Re-evaluate the active model on test")
    commands.add_parser("ablate", help="Hide one input field at a time on validation")
    commands.add_parser("status", help="Show the local release manifest")
    generate = commands.add_parser("generate", help="Complete one incident prompt")
    generate.add_argument("--service", choices=OWNERS, default="checkout")
    generate.add_argument("--env", choices=CHANNELS, default="prod")
    generate.add_argument("--signal", choices=CHECKS, default="timeout")
    args = parser.parse_args()
    registry = Registry()
    try:
        match args.action:
            case "demo":
                result = registry.promote(registry.register()["version"])
            case "train":
                result = registry.register(args.seed, args.epochs)
            case "promote":
                result = registry.promote(args.version)
            case "rollback":
                result = registry.rollback()
            case "evaluate":
                result = registry.evaluate()
            case "ablate":
                result = registry.ablate()
            case "status":
                result = registry.current()
            case "generate":
                prefix = prompt(args.service, args.env, args.signal)
                print(prefix, "->", registry.complete(prefix))
                return
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
