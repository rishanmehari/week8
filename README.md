# week8
# Medical Telegram Warehouse

An end-to-end ELT data product for Ethiopian medical Telegram channels. The project scrapes public Telegram messages, stores raw JSON and images in a data lake, loads data into PostgreSQL, transforms it with dbt into a star schema, enriches images with YOLOv8, exposes analytical endpoints with FastAPI, and orchestrates the workflow with Dagster.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
docker compose up -d postgres
