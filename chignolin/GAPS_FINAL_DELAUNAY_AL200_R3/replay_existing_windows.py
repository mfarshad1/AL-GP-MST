from pathlib import Path
import json
import numpy as np
import chignolin_gaps_array as ch

original_execute = ch.execute_md_array


def execute_with_reuse(root,pts,nodes,iteration):

    source = Path(
        (root/"replay_source.txt").read_text().strip()
    )

    results = {}
    missing = []
    reused = []

    nodes = list(dict.fromkeys(map(int,nodes)))


    if iteration <= 100:

        history = [
            json.loads(line)
            for line in
            (source/"replay_history.jsonl").read_text().splitlines()
            if line.strip()
        ]

        matches = [
            r for r in history
            if r["iteration"] == iteration
        ]

        assert len(matches) == 1
        assert set(nodes) == set(matches[0]["requested_nodes"]), (
            f"Replay diverged at AL{iteration}"
        )

        for g in nodes:
            w = source/"windows"/f"node_{g:04d}"

            assert all(
                (w/name).is_file()
                for name in [
                    "DONE","force.json","force_covariance.json"
                ]
            ), f"Missing historical MD at node {g}"

    if iteration == 101:

        with np.load(source/"analysis/step_100.npz") as old:
            with np.load(root/"analysis/step_100.npz") as new:

                assert np.array_equal(
                    old["paid_nodes"],new["paid_nodes"]
                )

                assert np.array_equal(
                    old["selected_nodes"],new["selected_nodes"]
                )

                np.testing.assert_allclose(
                    old["mean_kbt"],new["mean_kbt"],
                    atol=1e-6,rtol=1e-6,
                    equal_nan=True
                )

        print("AL100 REPLAY VERIFIED",flush=True)

    for g in nodes:

        assert g not in ch.VALIDATION

        old = source/"windows"/f"node_{g:04d}"
        new = root/"windows"/f"node_{g:04d}"

        required = [
            "DONE",
            "force.json",
            "force_covariance.json"
        ]

        if all((old/name).is_file() for name in required):

            d = json.loads(
                (old/"force.json").read_text()
            )

            assert np.allclose(
                d["center_nm"],pts[g]
            )

            if not new.exists():
                new.symlink_to(
                    old.resolve(),
                    target_is_directory=True
                )

            assert new.resolve() == old.resolve()

            results[g] = d
            reused.append(g)

        else:

            missing.append(g)

    print(
        f"[REPLAY AL {iteration:03d}] "
        f"Reused={len(reused)} "
        f"New_MD={len(missing)}",
        flush=True
    )

    if missing:
        results.update(
            original_execute(
                root,pts,missing,iteration
            )
        )

    record = {
        "iteration":iteration,
        "requested_nodes":nodes,
        "reused_nodes":reused,
        "new_md_nodes":missing
    }

    log = root/"replay_history.jsonl"

    with log.open("a") as f:
        f.write(json.dumps(record)+"\n")

    return results


def install():
    ch.execute_md_array = execute_with_reuse
