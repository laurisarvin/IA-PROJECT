.PHONY: build run stop restart logs shell status test clean help

IMAGE     = pneumoscan-ai
CONTAINER = pneumoscan_app
PORT      = 5000

build:       ## Construire l'image Docker
	docker compose build

run:         ## Démarrer en arrière-plan
	docker compose up -d
	@echo "Application disponible : http://localhost:$(PORT)"

run-fg:      ## Démarrer avec logs visibles
	docker compose up

stop:        ## Arrêter le conteneur
	docker compose down

restart:     ## Redémarrer
	docker compose restart

logs:        ## Logs en temps réel
	docker compose logs -f pneumoscan

shell:       ## Shell interactif dans le conteneur
	docker compose exec pneumoscan /bin/bash

status:      ## État + healthcheck
	docker compose ps

test:        ## Tester l'API /status
	@curl -s http://localhost:$(PORT)/api/status | python3 -m json.tool 2>/dev/null || \
	 curl -s http://localhost:$(PORT)/api/status

clean:       ## Supprimer image et volumes
	docker compose down -v --rmi local
	docker system prune -f

help:        ## Afficher cette aide
	@grep -E '^[a-z-]+:.*##' Makefile | awk 'BEGIN{FS=":.*##"}; {printf "  make %-12s %s\n", $$1, $$2}'
