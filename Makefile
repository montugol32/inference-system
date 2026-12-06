.PHONY: help proto build clean test fmt deps dev run-worker run-frontend run-client \
	integration-test docker-build docker-up docker-down docker-logs docker-clean docker-restart

help:
	@echo "Available targets"
	@echo "	proto			- Regenerate gRPC code (needs protoc and .venv with grpcio-tools)"
	@echo "	build			- Build bin/worker, bin/frontend, bin/gateway, bin/client"
	@echo "	clean			- Remove bin/"
	@echo "	test			- go test -race ./..."
	@echo "	fmt / deps		- go fmt / go mod download + tidy"
	@echo "	run-worker		- Run one worker (needs an ML service on :50060)"
	@echo "	run-frontend		- Run the frontend against localhost:50051"
	@echo "	run-client		- Send one request to localhost:8080"
	@echo "	integration-test	- End-to-end checks against the kind deployment"
	@echo "	docker-*		- Docker Compose stack: build, up, down, logs, clean, restart"

proto:
	protoc --go_out=. --go_opt=paths=source_relative\
		--go-grpc_out=. --go-grpc_opt=paths=source_relative\
		proto/inference/inference.proto

	protoc --go_out=. --go_opt=paths=source_relative \
	       --go-grpc_out=. --go-grpc_opt=paths=source_relative \
	       proto/ml_service/ml_service.proto

	protoc --go_out=. --go_opt=paths=source_relative \
	       --go-grpc_out=. --go-grpc_opt=paths=source_relative \
	       proto/router/router.proto
	
	./.venv/bin/python -m grpc_tools.protoc \
	    -I. \
	    --python_out=ml \
	    --grpc_python_out=ml \
	    proto/ml_service/ml_service.proto

	@echo "All proto files generated"

# The generated *.pb.go files are committed, so building never needs protoc.
build:
	@mkdir -p bin
	go build -o bin/worker ./cmd/worker
	go build -o bin/frontend ./cmd/frontend
	go build -o bin/gateway ./cmd/gateway
	go build -o bin/client ./cmd/client
	@echo "All binaries built"

clean:
	rm -rf bin/

test:
	go test -race ./...

fmt:
	go fmt ./...

deps:
	go mod download
	go mod tidy

dev: proto build

run-worker:
	./bin/worker --port 50051 --id worker-1 --python-ml-addr localhost:50060

run-frontend:
	./bin/frontend --port 8080 --target dns:///localhost:50051

run-client:
	./bin/client --addr localhost:8080 --text "hello"

integration-test:
	scripts/integration-test.sh

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

docker-clean:
	docker compose down -v --rmi local

docker-restart: docker-down docker-build docker-up
