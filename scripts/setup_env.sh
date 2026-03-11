#!/bin/bash

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

export QDRANT_HOST=localhost
export QDRANT_PORT=6333