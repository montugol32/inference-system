.PHONY: proto build clean test run-worker run-client help docker-build docker-up docker-down docker-logs docker-clean

help:
	@echo "Available targets"
	@echo "	proto		- Generate protobuf code"
	@echo "	build		- Build all binaries"
	@echo "	clean		- Remove build artifacts"
	@echo "	test		- Run tests"
	@echo "	run-worker	- Run the worker"
	@echo "	run-client	- Run the client"
	@echo "	dev		- Run proto + build"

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

build:proto
	@mkdir -p bin
	go build -o bin/worker ./cmd/worker
	go build -o bin/client ./cmd/client
	go build -o bin/frontend ./cmd/frontend
	@echo "All binaries build successfully"

clean:
	rm -rf bin/
	find proto -name "*.pb.go" -delete
	@echo "cleaned build artifacts"

test:
	go test -v -race ./...

run-worker:
	./bin/worker

run-worker-2:
	./bin/worker -port 50052 --id worker-2

run-client:
	./bin/client --text "hello"

run-frontend:
	./bin/frontend --port 8080  --worker localhost:50051,localhost:50052,localhost:50053

dev: proto build

deps:
	go mod download
	go mod tidy

fmt:
	go fmt ./...

run-workers:
	@echo "starting mulitple workers ..."
	./bin/worker --port 50051 --id worker-1 &
	./bin/worker --port 50052 --id worker-2 &
	./bin/worker --port 50053 --id worker-3 &
	@echo "started 3 workers on ports 50052, 50052, 50053"

run-system:
	@echo "Starting workers"
	docker compose up -d 
	@sleep 2
	@echo "Starting frontend"
	./bin/frontend --port 8080  --worker localhost:50051,localhost:50052,localhost:50053

stop-worker:
	@pkills -f "bin/worker" || true
	@echo "stopped all workers"

docker-build:
	docker build -f cmd/worker/Dockerfile -t inference-worker:latest .
	docker build -f cmd/client/Dockerfile -t inference-client:latest .
	@echo "docker image build"

docker-up:
	docker compose up -d 
	@echo "worker started in background"

docker-down:
	docker compose down 
	@echo "worker stopped"

docker-logs:
	docker compose logs -f

docker-clean:
	docker compose down -v
	docker rmi inference-worker:latest inference-client:latest || true
	@echo "docker cleaned"

docker-restart: docker-down docker-build docker-up
	@echo "Rebuilt and started"
