from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.database import connect

router = APIRouter(prefix="/api/priors", tags=["priors"])


class PriorUpdate(BaseModel):
    curiosity: float = Field(ge=0, le=1)
    stress_threshold: float = Field(ge=0, le=1)


@router.get("")
def get_priors(profile_id: int = Query(default=1, ge=1)) -> dict[str, float]:
    with connect() as connection:
        row = connection.execute(
            "SELECT curiosity, stress_threshold FROM personality_priors WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Personality priors not found")
    return {"curiosity": row[0], "stress_threshold": row[1]}


@router.post("")
def update_priors(
    update: PriorUpdate,
    profile_id: int = Query(default=1, ge=1),
) -> dict[str, float]:
    with connect() as connection:
        cursor = connection.execute(
            """
            UPDATE personality_priors
            SET curiosity = ?, stress_threshold = ?, updated_at = datetime('now')
            WHERE profile_id = ?
            """,
            (update.curiosity, update.stress_threshold, profile_id),
        )
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Profile priors not found")
    return {"curiosity": update.curiosity, "stress_threshold": update.stress_threshold}
