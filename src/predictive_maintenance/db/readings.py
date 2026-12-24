from datetime import datetime

from sqlalchemy import JSON, Engine, ForeignKey, create_engine, func, select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class Equipment(Base):
    __tablename__ = "equipment"

    unit_id: Mapped[int] = mapped_column(primary_key=True)
    active: Mapped[bool] = mapped_column(default=True)


class StoredReading(Base):
    __tablename__ = "sensor_readings"

    unit_id: Mapped[int] = mapped_column(primary_key=True)
    cycle: Mapped[int] = mapped_column(primary_key=True)
    values: Mapped[list[float]] = mapped_column(JSON)


class StoredPrediction(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(primary_key=True)
    unit_id: Mapped[int] = mapped_column(ForeignKey("equipment.unit_id"), index=True)
    cycle: Mapped[int]
    model_version: Mapped[str]
    predicted_rul: Mapped[float]
    failure_prob: Mapped[float]
    anomaly_score: Mapped[float]
    shap_top: Mapped[list[dict]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


def open_reading_store(database_url: str) -> Engine:
    engine = create_engine(database_url)
    if engine.dialect.name != "sqlite":
        engine.dispose()
        raise ValueError("the reading store currently requires SQLite")
    Base.metadata.create_all(engine)
    with Session(engine) as session, session.begin():
        # keep existing reading histories visible after upgrading from online-only serving
        units = select(StoredReading.unit_id).where(StoredReading.unit_id > 0).distinct()
        session.execute(insert(Equipment).from_select(["unit_id"], units).on_conflict_do_nothing())
    return engine


def _read_history(
    session: Session, unit_id: int, cycle: int, lookback: int,
) -> list[tuple[int, list[float]]]:
    query = select(StoredReading).where(
        StoredReading.unit_id == unit_id,
        StoredReading.cycle.between(cycle - lookback, cycle),
    ).order_by(StoredReading.cycle)
    return [(row.cycle, row.values) for row in session.scalars(query)]


def save_and_read_history(
    engine: Engine, unit_id: int, cycle: int, values: list[float], lookback: int,
) -> list[tuple[int, list[float]]]:
    with Session(engine) as session, session.begin():
        session.execute(insert(Equipment).values(unit_id=unit_id).on_conflict_do_nothing())
        statement = insert(StoredReading).values(unit_id=unit_id, cycle=cycle, values=values)
        session.execute(statement.on_conflict_do_update(
            index_elements=["unit_id", "cycle"], set_={"values": statement.excluded["values"]},
        ))
        return _read_history(session, unit_id, cycle, lookback)


def active_histories(
    engine: Engine, lookback: int,
) -> list[tuple[int, int, list[tuple[int, list[float]]]]]:
    with Session(engine) as session:
        latest = session.execute(
            select(StoredReading.unit_id, func.max(StoredReading.cycle))
            .join(Equipment, Equipment.unit_id == StoredReading.unit_id)
            .where(Equipment.active.is_(True))
            .group_by(StoredReading.unit_id)
            .order_by(StoredReading.unit_id)
        ).all()
        return [(unit, cycle, _read_history(session, unit, cycle, lookback))
                for unit, cycle in latest]


def save_predictions(engine: Engine, predictions: list[StoredPrediction]) -> None:
    if predictions:
        with Session(engine) as session, session.begin():
            session.add_all(predictions)
