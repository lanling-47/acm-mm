"""Configure local AI Hub authentication or list devices. Never upload models."""
import argparse
import configparser
import getpass
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configure", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path.home() / ".qai_hub" / "client.ini"
    if args.configure:
        token = getpass.getpass("AI Hub API token (hidden input): ").strip()
        if not token:
            raise SystemExit("No token supplied. No configuration changed.")
        config = configparser.ConfigParser(interpolation=None)
        if path.exists():
            config.read(path, encoding="utf-8")
        if "api" not in config:
            config["api"] = {}
        config["api"].update({
            "api_token": token,
            "api_url": "https://workbench.aihub.qualcomm.com",
            "web_url": "https://workbench.aihub.qualcomm.com",
        })
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as stream:
            config.write(stream)
        print(f"Saved token to SDK configuration at {path}. Token is not printed.")
    if args.check:
        if not path.exists():
            raise SystemExit("SDK authentication is not configured yet.")
        import qai_hub as hub
        try:
            devices = hub.get_devices()
        except Exception as error:
            # Avoid displaying exception text that could contain credentials.
            print(f"Device query failed ({type(error).__name__}). Check network and account authentication.")
            return 1
        rows = [{"name": d.name, "os": d.os, "attributes": d.attributes} for d in devices]
        output = Path(__file__).with_name("devices.json")
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Authenticated. Found {len(rows)} device entries. Saved to {output}.")
    if not args.configure and not args.check:
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
