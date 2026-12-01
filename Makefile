.PHONY: run test docker-build up up-local down

HOST ?= 0.0.0.0
PORT ?= 8642

run:
	.venv/bin/python -m agent.server --host $(HOST) --port $(PORT)

test:
	.venv/bin/python -m unittest discover -s tests -t . -q

docker-build:
	docker build -t agent-loop:local .

up:
	docker compose up --build -d

up-local:
	docker compose -f docker-compose.yml -f docker-compose.dev.local.yml up --build -d --wait

down:
	docker compose down
