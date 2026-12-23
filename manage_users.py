#!/usr/bin/env python3
"""
Look after the accounts people sign in with. Run it on the computer that runs the app.

    python manage_users.py list
    python manage_users.py reset-password asha.patel@glatt.com   # they forgot it
    python manage_users.py disable asha.patel@glatt.com          # they left: signed out at once
    python manage_users.py enable asha.patel@glatt.com

People create their own accounts in the app. An account is switched off rather than deleted, because
the responses it saved carry its name.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.accounts import AccountError, Accounts


def list_accounts(accounts: Accounts) -> None:
    found = accounts.store.all()
    if not found:
        print("There are no accounts yet. People create theirs on the sign-in page.")
    for account in found:
        last = account.last_login_at
        print(f"{account.user.email:40} {account.user.name:30} "
              f"{'switched off' if account.disabled else 'active':13} "
              f"last signed in: {last.astimezone():%d %b %Y %H:%M}" if last else
              f"{account.user.email:40} {account.user.name:30} "
              f"{'switched off' if account.disabled else 'active':13} never signed in")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="every account and when it was last used")
    for name, text in (("reset-password", "give someone a new password"),
                       ("disable", "switch an account off"),
                       ("enable", "switch an account back on")):
        commands.add_parser(name, help=text).add_argument("email")
    args = parser.parse_args(argv)

    accounts = Accounts()
    try:
        if args.command == "list":
            list_accounts(accounts)
        elif args.command == "reset-password":
            password = accounts.reset_password(args.email)
            print(f"New password for {args.email}: {password}\n"
                  "It is shown only now. Ask them to change it under their name in the app.")
        else:
            accounts.set_disabled(args.email, args.command == "disable")
            print(f"{args.email} is switched {'off' if args.command == 'disable' else 'on'}.")
    except AccountError as exc:
        print(exc.message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
