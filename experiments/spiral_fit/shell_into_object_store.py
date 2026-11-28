#!/usr/bin/env python3
"""shell_into_object_store.py <store.vcobj> <shell tifxyz dir> <out.json> [--name NAME] [--test]

Give a fit on villa main (f29334cd8) an outer shell of our own without a second copy of the team's object store.
Villa main reads the outer shell only from the store (the one surface tagged spiral-outer-shell; two tagged surfaces
are refused) and has no setting to choose it, but a fit can read the store exactly at a recorded position
(object_store_input_position: {store, generation, commit_sequence}; history is on in the team's store). So this
script makes three commits:

  1. ingest the shell (a copy of the tifxyz with meta.json uuid = uuid5(NAMESPACE, "patch:<NAME>") and tags
     ["spiral-outer-shell"]; frame {volume 20251211183505, scale_factor 0.25}: the level-2 frame of the team's shell
     of PHerc. 0332);
  2. retire the team's shell: the head now has exactly one shell, ours -> position P_ours (written to out.json; put
     it into the fit's overrides as object_store_input_position);
  3. retire ours and restore the team's shell (its last active version): the head is back to the team's shell alone,
     which every fit that reads the head then gets as before.

Checks after each commit: objects_by_tag("spiral-outer-shell") lists exactly the expected one. The team's objects are
untouched apart from the shell's retire and restore versions; no patch, fibre, point collection, track, link or
marker is changed. Work on a copy of the team's store all the same (the team's README says so of every run).
--test runs the same on a new scratch store (<store> must not exist) holding only our shell (step 2 then retires
nothing) to check the API calls first. Writes out.json: positions, UUIDs, the ingest report, the checks.

Run with the python of villa main's spiral-fitting environment (it has vc_object_store). The shell is the tifxyz
that experiments/spiral_fit/make_outer_shell.py writes (the recipe's <out>/store_<run>/outer_shell).
"""
import argparse
import json
import os
import shutil
import tempfile
import uuid

from vc_object_store import ObjectStore, object_reference

TAG = "spiral-outer-shell"
NAMESPACE = uuid.UUID("6f1d2c1e-9a52-4f43-9c1e-332032026112")  # the namespace of the UUIDs this script gives shells
FRAME = {"volume_uuid": "20251211183505", "scale_factor": 0.25}
AUTHOR, HOSTNAME = "windcon", "windcon"


def tagged(store):
    return sorted(r["uuid"] for r in store.objects_by_tag(TAG))


def position(store):
    s = store.status()
    return {"store": str(s["store"]), "generation": str(s["generation"]), "commit_sequence": int(s["commit_sequence"])}


def expected(store, uuids):
    """The checked-write expectation of every object a lifecycle change touches: its current complete reference
    (a retired object keeps its record, so it has one too)."""
    return {u: object_reference(store.object(u)) for u in uuids}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("store")
    ap.add_argument("shell")
    ap.add_argument("out")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--name", default="outer_shell_from_mask",
                    help="the shell's name in the store; its UUID is uuid5(NAMESPACE, 'patch:<name>') (one per shell)")
    a = ap.parse_args()
    ours_uuid = str(uuid.uuid5(NAMESPACE, f"patch:{a.name}"))
    work = tempfile.mkdtemp(prefix="shell_")
    src = os.path.join(work, a.name)
    shutil.copytree(a.shell, src)
    with open(os.path.join(src, "meta.json")) as f:
        meta = json.load(f)
    meta.update(uuid=ours_uuid, tags=[TAG])
    with open(os.path.join(src, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if a.test:
        store = ObjectStore.create(a.store, author=AUTHOR, hostname=HOSTNAME)
    else:
        store = ObjectStore.open(a.store, author=AUTHOR, hostname=HOSTNAME)
    rec = {"store": os.path.abspath(a.store), "shell_source": os.path.abspath(a.shell), "ours": ours_uuid,
           "start": position(store), "tagged_start": tagged(store)}
    team = rec["tagged_start"]
    if not a.test and len(team) != 1:
        raise SystemExit(f"expected one tagged shell at the start, found {team}")
    rec["team_shell_edges"] = {t: len(store.edges_of(t)) for t in team}
    if any(rec["team_shell_edges"].values()):
        raise SystemExit(f"the team's shell has relationships {rec['team_shell_edges']}: not retired; nothing written")
    report = store.ingest_geometry_source("surface", src, coordinate_context=FRAME)
    rec["ingest"] = {k: report.get(k) for k in ("ingested", "problems", "uuids", "existing", "fatal_error")}
    if report.get("problems") or ours_uuid not in (report.get("uuids") or []):
        raise SystemExit(f"ingest failed: {rec['ingest']}")
    try:  # from here on a failure must leave the team's shell as the only tagged one at the head
        rec["ours_record"] = {k: v for k, v in store.object(ours_uuid).items() if k in ("tags", "meta", "kind", "name")}
        if team:
            with store.write(expected_versions=expected(store, team)) as w:
                for t in team:
                    w.retire_object(t)
        rec["P_ours"] = position(store)
        rec["tagged_P_ours"] = tagged(store)
        if rec["tagged_P_ours"] != [ours_uuid]:
            raise RuntimeError(f"after step 2 the tagged shells are {rec['tagged_P_ours']}")
        with store.write(expected_versions=expected(store, [ours_uuid] + team)) as w:
            w.retire_object(ours_uuid)
            for t in team:
                w.restore_object(t)
    except Exception as exc:
        live = tagged(store)
        with store.write(expected_versions=expected(store, [u for u in [ours_uuid] + team])) as w:
            if ours_uuid in live:
                w.retire_object(ours_uuid)
            for t in team:
                if t not in live:
                    w.restore_object(t)
        raise SystemExit(f"swap failed ({exc}); head repaired, tagged shells now {tagged(store)}")
    rec["P_team_restored"] = position(store)
    rec["tagged_end"] = tagged(store)
    if rec["tagged_end"] != team:
        raise SystemExit(f"after step 3 the tagged shells are {rec['tagged_end']}, expected {team}")
    if a.test:  # the restore call of step 3 on a store without the team's shell: restore ours
        with store.write(expected_versions=expected(store, [ours_uuid])) as w:
            w.restore_object(ours_uuid)
        rec["test_restored"] = tagged(store)
        if rec["test_restored"] != [ours_uuid]:
            raise SystemExit(f"test restore: tagged shells are {rec['test_restored']}")
    store.close()
    shutil.rmtree(work)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1, default=str)
    print(json.dumps({k: rec[k] for k in ("start", "P_ours", "P_team_restored", "tagged_start", "tagged_P_ours",
                                          "tagged_end")}, default=str))


if __name__ == "__main__":
    main()
