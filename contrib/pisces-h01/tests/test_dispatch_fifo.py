"""Complete A between the dispatcher sweep and admission of C, with B already queued."""
import tempfile
import unittest
from native import Native,until


class Dispatch(unittest.TestCase):
    def test_existing_head_precedes_new_payload_even_after_last_step_exits(self):
        with tempfile.TemporaryDirectory() as folder,Native(folder) as n:
            # Synchronize only the time of the real jq invocation. Feed the
            # dispatcher the unaltered result of parsing the actual record.
            jq=n.home/"jq"
            jq.write_text(r"""#!/bin/bash
if [[ "$*" != *".launched_by"* || "$*" != *"join("* ]]; then exec /usr/bin/jq "$@"; fi
raw=$(cat)
if [[ "$(printf %s "$raw" | /usr/bin/jq -r '.content')" == C ]]; then
    read -r pid _ < "$IDENTITY_DIR/run/step_pids" || exit 71
    : > "$IDENTITY_DIR/release"
    for ((i=0;i<600;i++)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            : > "$IDENTITY_DIR/crossed"
            break
        fi
        sleep .02
    done
fi
printf '%s' "$raw" | /usr/bin/jq "$@"
""")
            jq.chmod(0o700)
            n.env.update(PATH=str(n.home)+":"+n.env["PATH"],THINKERS_DIR=str(n.home/"selected"))
            worker=n.home/"selected"/"reader"
            worker.mkdir(parents=True)
            (worker/"subscriptions.jsonl").write_text('{"types":["action"]}\n')
            step=worker/"step"
            step.write_text(r"""#!/bin/bash
value=$(/usr/bin/jq -r '.content')
echo "$value" >> "$IDENTITY_DIR/sequence"
if [[ "$value" == A ]]; then
    for ((i=0;i<1200;i++)); do
        [[ ! -f "$IDENTITY_DIR/release" ]] || break
        sleep .05
    done
fi
""")
            step.chmod(0o700)
            n.start()
            record=n.id/"sequence"
            n.append("action",source="probe",content="A")
            until(record.exists,label="A entered")
            n.append("action",source="probe",content="B")
            until(lambda:any((n.run/"pending").glob("reader.action.*")),label="B queued")
            n.append("action",source="probe",content="C")
            until((n.id/"crossed").exists,label="previous worker exited")
            until(lambda:len(record.read_text().splitlines())>=3,label="queue drained")
            n.drain_steps()
            self.assertEqual(record.read_text().splitlines(),["A","B","C"])
