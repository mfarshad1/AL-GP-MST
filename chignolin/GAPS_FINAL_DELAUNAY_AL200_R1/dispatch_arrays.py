
import json
import time
import subprocess
from pathlib import Path

root = Path.cwd()
requests = root/"requests"

while not (root/"FINISHED").exists():

    for batch in sorted(requests.glob("AL_*")):

        request = batch/"request.json"

        if not request.exists():
            continue

        if (batch/"SUCCESS").exists():
            continue

        if (batch/"FAILED").exists():
            raise SystemExit(f"Failed batch: {batch}")

        data = json.loads(request.read_text())
        nodes = data["nodes"]

        jobfile = batch/"job_id.txt"

        if not jobfile.exists():

            output = subprocess.check_output([
                "qsub","-terse",
                "-t",f"1-{len(nodes)}","-tc","100",
                "-v",f"BATCH_DIR={batch}",
                "-o",str(root/"logs"),
                str(root/"submit_array_window.sge")
            ],text=True,cwd=root).strip()

            job = output.split(".")[0]
            jobfile.write_text(job+"\n")

            print(
                "SUBMITTED",batch.name,
                "JOB",job,
                "WINDOWS",len(nodes),
                flush=True
            )

        job = jobfile.read_text().strip()

        if list(batch.glob("FAILED_*")):
            (batch/"FAILED").write_text(
                "One or more MD windows failed"
            )
            raise SystemExit(f"Failed batch: {batch}")

        complete = all([
            (
                (root/"windows"/f"node_{g:04d}"/"DONE").exists()
                and
                (root/"windows"/f"node_{g:04d}"/"force_covariance.json").exists()
            )
            for g in nodes
        ])

        if complete:
            (batch/"SUCCESS").touch()
            print("COMPLETED",batch.name,flush=True)

    time.sleep(20)

print("GAPS campaign finished",flush=True)
