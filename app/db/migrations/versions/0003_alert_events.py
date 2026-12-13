"""Store deduplicated Alertmanager events."""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_alert_events"
down_revision: Union[str, None] = "0002_monitoring_run_outcomes"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "alert_events",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("fingerprint", sa.Text(), nullable=False),
        sa.Column("starts_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("alertname", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.UniqueConstraint(
            "fingerprint",
            "starts_at",
            name="uq_alert_events_fingerprint_starts_at",
        ),
    )
    op.create_index("ix_alert_events_received_at", "alert_events", ["received_at"])


def downgrade() -> None:
    op.drop_index("ix_alert_events_received_at", table_name="alert_events")
    op.drop_table("alert_events")
