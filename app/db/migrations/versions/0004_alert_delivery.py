"""Track Alertmanager delivery attempts to Airflow."""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0004_alert_delivery"
down_revision: Union[str, None] = "0003_alert_events"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "alert_events",
        sa.Column(
            "delivery_status",
            sa.Text(),
            nullable=False,
            server_default="pending_delivery",
        ),
    )
    op.add_column(
        "alert_events",
        sa.Column("delivery_attempts", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("alert_events", sa.Column("next_delivery_at", sa.DateTime(timezone=True)))
    op.add_column("alert_events", sa.Column("delivery_error", sa.Text()))
    op.add_column("alert_events", sa.Column("dag_run_id", sa.Text()))
    op.execute("UPDATE alert_events SET delivery_status = 'delivered'")
    op.create_index(
        "ix_alert_events_delivery",
        "alert_events",
        ["delivery_status", "next_delivery_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_alert_events_delivery", table_name="alert_events")
    op.drop_column("alert_events", "dag_run_id")
    op.drop_column("alert_events", "delivery_error")
    op.drop_column("alert_events", "next_delivery_at")
    op.drop_column("alert_events", "delivery_attempts")
    op.drop_column("alert_events", "delivery_status")
