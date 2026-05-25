#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:-${ROOT}/aidi_job_submit.json}"

exec RoboOrchardJob-AIDISubmit submit_from_config --config "${CONFIG}"
