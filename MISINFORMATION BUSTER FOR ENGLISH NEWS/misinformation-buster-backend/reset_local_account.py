import base64
import getpass
import hashlib
import hmac
import os
import secrets
import sqlite3
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(BACKEND_DIR / "users.sqlite3")))
if not DATABASE_PATH.is_absolute():
    DATABASE_PATH = Path.cwd() / DATABASE_PATH


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    encoded_salt = base64.urlsafe_b64encode(salt).decode()
    encoded_digest = base64.urlsafe_b64encode(digest).decode()
    return f"{encoded_salt}:{encoded_digest}"


def main() -> int:
    if not DATABASE_PATH.is_file():
        print(f"Database not found: {DATABASE_PATH}")
        return 1

    email = input("Account email: ").strip().lower()
    if not email:
        print("Email is required.")
        return 1

    with sqlite3.connect(DATABASE_PATH) as connection:
        connection.row_factory = sqlite3.Row
        user = connection.execute(
            "SELECT email, is_verified FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        if user is None:
            print("No account with that email exists in this local database.")
            return 1

        password = getpass.getpass("New password (8-128 characters): ")
        if not 8 <= len(password) <= 128:
            print("Password must be between 8 and 128 characters.")
            return 1
        confirmation = getpass.getpass("Confirm new password: ")
        if not hmac.compare_digest(password, confirmation):
            print("Passwords did not match; no changes were made.")
            return 1

        mark_verified = False
        if not user["is_verified"]:
            answer = input(
                "This account is unverified. Mark it verified on this local app? [y/N]: "
            ).strip().lower()
            if answer != "y":
                print("No changes were made. Email verification is still required to sign in.")
                return 1
            mark_verified = True

        if mark_verified:
            connection.execute(
                "UPDATE users SET password_hash = ?, is_verified = 1 WHERE email = ?",
                (hash_password(password), user["email"]),
            )
        else:
            connection.execute(
                "UPDATE users SET password_hash = ? WHERE email = ?",
                (hash_password(password), user["email"]),
            )

        reset_table = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'password_reset_codes'"
        ).fetchone()
        if reset_table is not None:
            connection.execute(
                "DELETE FROM password_reset_codes WHERE email = ?",
                (user["email"],),
            )
        connection.commit()

    print("Password updated. You can now sign in with the new password.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
