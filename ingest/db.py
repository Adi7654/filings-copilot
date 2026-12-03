"""Postgres connection using pg8000, a pure-Python driver.

pg8000 ships no compiled DLLs, so it works on machines where Windows Smart App
Control (or another application-control policy) blocks psycopg's libpq DLL.
Vectors are sent as text literals ('[0.1,0.2,...]') and cast with ::vector,
which needs no driver-specific adapter.
"""
import ssl
from urllib.parse import parse_qs, unquote, urlparse

import pg8000.dbapi

from ingest.config import DATABASE_URL


def connect(url: str | None = None):
    import ingest.db as _self  # read at call time, so tests can point at a separate database
    u = urlparse(url or _self.DATABASE_URL)
    params = parse_qs(u.query)
    ssl_context = None
    if params.get("sslmode", ["disable"])[0] in {"require", "verify-ca", "verify-full"}:
        ssl_context = ssl.create_default_context()   # e.g. Neon, Supabase
    conn = pg8000.dbapi.connect(
        user=unquote(u.username or ""),
        password=unquote(u.password or ""),
        host=u.hostname or "localhost",
        port=u.port or 5432,
        database=(u.path or "/postgres").lstrip("/"),
        ssl_context=ssl_context,
    )
    conn.autocommit = True
    return conn


def to_vector(values) -> str:
    """numpy array / list -> pgvector text literal."""
    return "[" + ",".join(f"{float(x):.7g}" for x in values) + "]"
