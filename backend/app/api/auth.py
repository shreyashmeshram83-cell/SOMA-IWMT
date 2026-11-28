from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.database import connect

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    name: str = Field(default="Default", min_length=1, max_length=80)


@router.post("/login")
def login(request: LoginRequest) -> dict[str, object]:
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Profile name cannot be blank")

    with connect() as connection:
        row = connection.execute(
            "SELECT id, name FROM agent_profiles WHERE name = ? COLLATE NOCASE",
            (name,),
        ).fetchone()
        if row is None:
            cursor = connection.execute(
                "INSERT INTO agent_profiles(name) VALUES (?)",
                (name,),
            )
            profile_id = cursor.lastrowid
            if profile_id is None:
                raise HTTPException(status_code=500, detail="Unable to create profile")
            connection.execute(
                "INSERT INTO personality_priors(profile_id) VALUES (?)",
                (profile_id,),
            )
            stored_name = name
        else:
            profile_id, stored_name = row

        priors = connection.execute(
            """
            SELECT curiosity, stress_threshold
            FROM personality_priors
            WHERE profile_id = ?
            """,
            (profile_id,),
        ).fetchone()

    return {
        "profile_id": profile_id,
        "name": stored_name,
        "priors": {
            "curiosity": priors[0],
            "stress_threshold": priors[1],
        },
    }
