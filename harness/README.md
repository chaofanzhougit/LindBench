# harness/

Matrix runner: repeats, cold/warm orchestration, environment capture, schema
writer, overhead audit (PROJECT_ANCHOR §6). The harness validates adapter
payloads and **never re-times across the IPC boundary** (§6.4); timing
boundaries are normative in RFC §4.6.
