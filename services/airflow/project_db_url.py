"""Print an escaped SQLAlchemy URL for the project's application database."""

import os

from sqlalchemy.engine import URL

url = URL.create(
    "postgresql+psycopg",
    username=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
    host="postgres",
    port=5432,
    database=os.getenv("POSTGRES_DB", "mlops"),
)
print(url.render_as_string(hide_password=False))
