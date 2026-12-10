"""Sensör, karar, HITL onay ve durum hafızası logları (SQLite, standart kütüphane).

Tablolar:
  * sensor_logs         : ham IoT sensör okumaları
  * decision_logs       : sistem ve kullanıcı karar izleri
  * approval_logs       : FAZ 4 Human-in-the-Loop onay kayıtları (pending/approved/rejected/modified)
  * action_state_memory : FAZ 4 Cooldown & durum hafızası (son uygulanan eylem ve sensör anlık görüntüsü)

':memory:' ile test edilebilir.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_DB = Path(__file__).resolve().parent / "logs.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sensor_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, crop TEXT, moisture REAL, n REAL, p REAL, k REAL, ec REAL, ph REAL, temp REAL
);
CREATE TABLE IF NOT EXISTS decision_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, crop TEXT, stage TEXT, action TEXT NOT NULL,
    amount REAL, unit TEXT, reasoning TEXT, context TEXT
);
CREATE TABLE IF NOT EXISTS approval_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_ts TEXT NOT NULL,
    decided_ts TEXT,
    crop TEXT NOT NULL,
    stage TEXT,
    action_type TEXT NOT NULL,
    status TEXT NOT NULL,
    proposed_amount REAL NOT NULL,
    final_amount REAL,
    unit TEXT NOT NULL,
    proposed_details TEXT,
    final_details TEXT,
    system_reason TEXT,
    user_reason TEXT,
    sensor_snapshot TEXT
);
CREATE TABLE IF NOT EXISTS action_state_memory (
    crop TEXT NOT NULL,
    action_type TEXT NOT NULL,
    last_ts TEXT NOT NULL,
    stage TEXT,
    decision_status TEXT NOT NULL,
    applied_amount REAL NOT NULL,
    unit TEXT NOT NULL,
    moisture REAL,
    n REAL,
    p REAL,
    k REAL,
    ec REAL,
    ph REAL,
    details TEXT,
    PRIMARY KEY (crop, action_type)
);
"""

_VALID_APPROVAL_STATUS = {"pending", "approved", "rejected", "modified"}


def _iso(ts: Optional[datetime | str]) -> str:
    if ts is None:
        return datetime.now().isoformat()
    return ts.isoformat() if isinstance(ts, datetime) else str(ts)


def _dump_json(value: Optional[dict]) -> Optional[str]:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, default=str)


def _load_json(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {"value": data}
    except (TypeError, ValueError):
        return None


def _decode_approval_row(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["proposed_details"] = _load_json(d.get("proposed_details")) or {}
    d["final_details"] = _load_json(d.get("final_details"))
    d["sensor_snapshot"] = _load_json(d.get("sensor_snapshot")) or {}
    return d


def _decode_memory_row(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["details"] = _load_json(d.get("details")) or {}
    return d


class LogStore:
    def __init__(self, db_path: str | Path = DEFAULT_DB):
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # ---- FAZ 1-3: Sensör ve karar logları ----
    def log_sensor(self, reading: Dict[str, Any], crop: Optional[str] = None, ts: Optional[datetime] = None) -> int:
        ts_val = _iso(ts or reading.get("timestamp"))
        cur = self.conn.execute(
            "INSERT INTO sensor_logs (ts,crop,moisture,n,p,k,ec,ph,temp) VALUES (?,?,?,?,?,?,?,?,?)",
            (ts_val, crop, reading.get("moisture"), reading.get("n"), reading.get("p"), reading.get("k"),
             reading.get("ec"), reading.get("ph"), reading.get("temp")),
        )
        self.conn.commit()
        return cur.lastrowid

    def log_decision(self, action: str, crop: Optional[str] = None, stage: Optional[str] = None,
                     amount: Optional[float] = None, unit: Optional[str] = None,
                     reasoning: str = "", context: Optional[dict] = None,
                     ts: Optional[datetime] = None) -> int:
        cur = self.conn.execute(
            "INSERT INTO decision_logs (ts,crop,stage,action,amount,unit,reasoning,context) VALUES (?,?,?,?,?,?,?,?)",
            (_iso(ts), crop, stage, action, amount, unit, reasoning,
             json.dumps(context or {}, ensure_ascii=False, default=str)),
        )
        self.conn.commit()
        return cur.lastrowid

    def recent_sensor(self, limit: int = 20, crop: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._recent("sensor_logs", limit, crop)

    def recent_decisions(self, limit: int = 20, crop: Optional[str] = None) -> List[Dict[str, Any]]:
        return self._recent("decision_logs", limit, crop)

    def _recent(self, table: str, limit: int, crop: Optional[str]) -> List[Dict[str, Any]]:
        q, args = f"SELECT * FROM {table}", []
        if crop:
            q += " WHERE crop=?"
            args.append(crop)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        return [dict(r) for r in self.conn.execute(q, args)]

    # ---- FAZ 4: HITL onay kayıtları ----
    def log_approval_request(
        self,
        crop: str,
        stage: Optional[str],
        action_type: str,
        proposed_amount: float,
        unit: str,
        status: str = "pending",
        final_amount: Optional[float] = None,
        proposed_details: Optional[dict] = None,
        final_details: Optional[dict] = None,
        system_reason: str = "",
        user_reason: str = "",
        sensor_snapshot: Optional[dict] = None,
        created_ts: Optional[datetime] = None,
        decided_ts: Optional[datetime] = None,
    ) -> int:
        if status not in _VALID_APPROVAL_STATUS:
            raise ValueError(f"Geçersiz onay durumu: '{status}'. Geçerli: {sorted(_VALID_APPROVAL_STATUS)}")
        c_ts = _iso(created_ts)
        d_ts = _iso(decided_ts) if decided_ts is not None else (c_ts if status != "pending" else None)
        cur = self.conn.execute(
            """INSERT INTO approval_logs (
                created_ts, decided_ts, crop, stage, action_type, status,
                proposed_amount, final_amount, unit, proposed_details, final_details,
                system_reason, user_reason, sensor_snapshot
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (c_ts, d_ts, crop, stage, action_type, status, proposed_amount, final_amount, unit,
             _dump_json(proposed_details or {}), _dump_json(final_details),
             system_reason, user_reason, _dump_json(sensor_snapshot or {})),
        )
        self.conn.commit()
        return cur.lastrowid

    def update_approval_decision(
        self,
        approval_id: int,
        status: str,
        final_amount: Optional[float] = None,
        final_details: Optional[dict] = None,
        user_reason: str = "",
        decided_ts: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        if status not in _VALID_APPROVAL_STATUS:
            raise ValueError(f"Geçersiz onay durumu: '{status}'. Geçerli: {sorted(_VALID_APPROVAL_STATUS)}")
        existing = self.get_approval(approval_id)
        if existing is None:
            raise KeyError(f"Onay kaydı bulunamadı: id={approval_id}")
        d_ts = _iso(decided_ts) if status != "pending" else None
        self.conn.execute(
            """UPDATE approval_logs
               SET status=?, final_amount=?, final_details=?, user_reason=?, decided_ts=?
               WHERE id=?""",
            (status, final_amount, _dump_json(final_details), user_reason, d_ts, approval_id),
        )
        self.conn.commit()
        updated = self.get_approval(approval_id)
        assert updated is not None
        return updated

    def get_approval(self, approval_id: int) -> Optional[Dict[str, Any]]:
        row = self.conn.execute("SELECT * FROM approval_logs WHERE id=?", (approval_id,)).fetchone()
        return _decode_approval_row(row) if row else None

    def recent_approvals(
        self, limit: int = 20, crop: Optional[str] = None, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        q, clauses, args = "SELECT * FROM approval_logs", [], []
        if crop:
            clauses.append("crop=?")
            args.append(crop)
        if status:
            clauses.append("status=?")
            args.append(status)
        if clauses:
            q += " WHERE " + " AND ".join(clauses)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        return [_decode_approval_row(r) for r in self.conn.execute(q, args)]

    # ---- FAZ 4: Cooldown & durum hafızası ----
    def save_action_memory(
        self,
        crop: str,
        action_type: str,
        applied_amount: float,
        unit: str,
        decision_status: str = "approved",
        stage: Optional[str] = None,
        sensor_snapshot: Optional[Dict[str, Any]] = None,
        details: Optional[Dict[str, Any]] = None,
        ts: Optional[datetime] = None,
    ) -> None:
        snap = sensor_snapshot or {}
        self.conn.execute(
            """INSERT INTO action_state_memory (
                crop, action_type, last_ts, stage, decision_status, applied_amount, unit,
                moisture, n, p, k, ec, ph, details
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(crop, action_type) DO UPDATE SET
                last_ts=excluded.last_ts,
                stage=excluded.stage,
                decision_status=excluded.decision_status,
                applied_amount=excluded.applied_amount,
                unit=excluded.unit,
                moisture=excluded.moisture,
                n=excluded.n,
                p=excluded.p,
                k=excluded.k,
                ec=excluded.ec,
                ph=excluded.ph,
                details=excluded.details""",
            (
                crop, action_type, _iso(ts), stage, decision_status, applied_amount, unit,
                snap.get("moisture_pct", snap.get("moisture")),
                snap.get("n_ppm", snap.get("n")),
                snap.get("p_ppm", snap.get("p")),
                snap.get("k_ppm", snap.get("k")),
                snap.get("ec_ds_m", snap.get("ec")),
                snap.get("ph"),
                _dump_json(details or {}),
            ),
        )
        self.conn.commit()

    def get_action_memory(self, crop: str, action_type: str) -> Optional[Dict[str, Any]]:
        row = self.conn.execute(
            "SELECT * FROM action_state_memory WHERE crop=? AND action_type=?",
            (crop, action_type),
        ).fetchone()
        return _decode_memory_row(row) if row else None

    def list_action_memory(self, crop: Optional[str] = None) -> List[Dict[str, Any]]:
        if crop:
            rows = self.conn.execute("SELECT * FROM action_state_memory WHERE crop=?", (crop,))
        else:
            rows = self.conn.execute("SELECT * FROM action_state_memory")
        return [_decode_memory_row(r) for r in rows]

    def clear_action_memory(self, crop: Optional[str] = None, action_type: Optional[str] = None) -> None:
        if crop and action_type:
            self.conn.execute("DELETE FROM action_state_memory WHERE crop=? AND action_type=?", (crop, action_type))
        elif crop:
            self.conn.execute("DELETE FROM action_state_memory WHERE crop=?", (crop,))
        else:
            self.conn.execute("DELETE FROM action_state_memory")
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
