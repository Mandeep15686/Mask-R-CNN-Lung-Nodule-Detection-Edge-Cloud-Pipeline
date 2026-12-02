"""Persist validation total loss in training runs.

Revision ID: 0003
Revises: 0002
"""
from alembic import op
import sqlalchemy as sa


revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("training_runs")}
    if "val_total_loss" not in columns:
        op.add_column("training_runs", sa.Column("val_total_loss", sa.Float(), nullable=True))


def downgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("training_runs")}
    if "val_total_loss" in columns:
        op.drop_column("training_runs", "val_total_loss")
