"""Persistent skill registry. Only simulator validation can promote a candidate."""
import fcntl
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile

from household.skill_paths import library_dir
from household.motor_policy import EFFECTS, motor_id
from household.skill_programs import canonical, compile_program, fingerprint, recovery_rules


def student_versions(decisions):
    """Preserve attempted versions and distinguish completed executions from failed selections."""
    versions = {}
    for turn in decisions:
        if "invoked_version" in turn:
            digest = turn["invoked_version"]["digest"]
            versions[digest] = versions.get(digest, False) or turn.get("execution", {}).get("ok") is True
    return versions


class SkillStore:
    def __init__(self, data):
        folder = library_dir(data)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "registry.sqlite3"
        with closing(self.connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS versions
                (name TEXT NOT NULL, digest TEXT NOT NULL, runtime TEXT NOT NULL,
                 source TEXT NOT NULL, contract TEXT NOT NULL, evidence TEXT NOT NULL,
                 PRIMARY KEY(name, digest, runtime, contract))""")

            db.execute("""CREATE TABLE IF NOT EXISTS uses
                (digest TEXT, runtime TEXT, episode TEXT, passed INTEGER,
                 PRIMARY KEY(digest,runtime,episode))""")

    def record_use(self, runtime, digest, episode, passed):
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO uses VALUES (?,?,?,?)", (digest, runtime, episode, int(passed)))

        self.write_handbook(runtime)

    def write_handbook(self, runtime):
        directory = self.path.parent / "handbooks"
        directory.mkdir(exist_ok=True)
        # Serialize snapshot writers. A slower earlier snapshot must not supersede a new admission.
        with (directory / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            target = directory / (runtime + ".json")
            with NamedTemporaryFile(mode="w", dir=directory, delete=False) as out:
                json.dump(self.handbook(runtime), out, ensure_ascii=False, indent=2)
            Path(out.name).replace(target)
        return target

    def handbook(self, runtime):
        """One document shared by routing, code synthesis and the human-readable export."""
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT name,digest,source,contract FROM versions
                              WHERE runtime=? ORDER BY name,rowid DESC""", (runtime,))
            entries = []
            for name, digest, source, contract in rows:
                program = json.loads(source)
                count, passes = db.execute("SELECT count(*), coalesce(sum(passed),0) FROM uses WHERE digest=? AND runtime=?",
                                           (digest, runtime)).fetchone()
                entries.append(dict(name=name, digest=digest, contract=contract, program=program,
                                    student_trials=count, student_passes=passes))
            return entries

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def register_validated(self, program, runtime, contract, receipts, scenarios):
        compile_program(program)
        digest = fingerprint(program)
        covered = {rule for r in receipts for rule in r.get("recovery_triggered", [])}
        valid = (set(recovery_rules(program["steps"])) <= covered and len(receipts) == len(scenarios) >= 2
                 and [r["scenario"] for r in receipts] == list(scenarios)
                 and len({r["episode"] for r in receipts}) == len(receipts)
                 and all(r["passed"] is True and r["program_sha256"] == digest
                         and r["runtime_sha256"] == runtime and r["contract"] == contract for r in receipts))
        if "primitive" in program:
            spec = program["primitive"]
            valid = valid and len({r["seed"] for r in receipts}) == len(receipts) and all(
                any(w["motor"] == motor_id(spec) and w["effect"] == spec["effect"]
                    and w["observed"] >= EFFECTS[spec["effect"]] and w["updates"] > 0
                    for w in r.get("motor_witnesses", [])) for r in receipts)
        if not valid:
            raise ValueError("incomplete simulator verification")
        with closing(self.connect()) as db, db:
            db.execute("INSERT OR IGNORE INTO versions VALUES (?,?,?,?,?,?)",
                       (program["name"], digest, runtime, canonical(program), contract, canonical(receipts)))
        self.write_handbook(runtime)
        return digest

    def motors(self, runtime):
        """Definitions and their admission evidence live in the same immutable program row."""
        result = {}
        with closing(self.connect()) as db:
            for (source,) in db.execute("SELECT source FROM versions WHERE runtime=?", (runtime,)):
                spec = json.loads(source).get("primitive")
                if spec is not None:
                    result[motor_id(spec)] = spec
        return result

    def catalog(self, runtime):
        catalog = []
        for item in self.handbook(runtime):
            program = item["program"]
            desc = program["description"]
            if "lesson" in program:
                desc += " " + " ".join(f"{key}: {value}" for key, value in program["lesson"].items())
            catalog.append(dict(name=item["name"], digest=item["digest"], contract=item["contract"], description=desc))
        return catalog

    def resolve(self, name, runtime, digest=None):
        sql = "SELECT source FROM versions WHERE runtime=? AND name=?"
        args = [runtime, name]
        if digest:
            sql += " AND digest=?"
            args.append(digest)
        with closing(self.connect()) as db:
            row = db.execute(sql + " ORDER BY rowid DESC LIMIT 1", args).fetchone()
        if row is None:
            raise ValueError("skill has no validated version for this controller")
        return compile_program(json.loads(row[0]))
