"""Explicit local maintenance command; not an HTTP endpoint."""
from datetime import datetime, timezone
from app.config import Settings
from app.adapters.sqlite_store import SQLiteContextStore


def main():
    settings = Settings.from_env()
    store = SQLiteContextStore(settings.sqlite_path)
    print("Expired contexts deleted:", store.purge_expired(datetime.now(timezone.utc)))


if __name__ == "__main__":
    main()
