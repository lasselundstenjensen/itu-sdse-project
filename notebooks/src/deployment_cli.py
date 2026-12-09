import argparse
import json
from deploy_pipeline import deploy_pipeline
from serve import main as serve_main


def main():

    parser = argparse.ArgumentParser(
        description="Vial classifier deployment CLI"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subparsers.add_parser("deploy")
    subparsers.add_parser("serve")
    subparsers.add_parser("health")

    args = parser.parse_args()

    if args.command == "deploy":

        result = deploy_pipeline()

        print(
            json.dumps(
                result,
                indent=2,
                default=str,
            )
        )

    elif args.command == "serve":

        serve_main()

    elif args.command == "health":

        print(
            "Deployment stack installed."
        )


if __name__ == "__main__":
    main()