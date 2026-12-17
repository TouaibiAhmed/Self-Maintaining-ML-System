"""Alerts now start Prefect flow runs instead of Airflow DAG runs."""

from typing import Sequence, Union

from alembic import op

revision: str = "0005_prefect_flow_run"
down_revision: Union[str, None] = "0004_alert_delivery"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.alter_column("alert_events", "dag_run_id", new_column_name="flow_run_id")


def downgrade() -> None:
    op.alter_column("alert_events", "flow_run_id", new_column_name="dag_run_id")
