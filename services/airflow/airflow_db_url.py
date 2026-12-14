"""Print an escaped SQLAlchemy URL for Airflow's metadata database."""

import os

from sqlalchemy.engine import URL

url = URL.create(
    "postgresql+psycopg2",
    username=os.environ["POSTGRES_USER"],
    password=os.environ["POSTGRES_PASSWORD"],
    host="postgres",
    port=5432,
    database="airflow",
)
print(url.render_as_string(hide_password=False))
