# Distributed ML Inference System

A production-grade distributed inference system built with Go and gRPC.

## Setup

1. Install dependencies:
```bash
apt-get install protobuf-compiler
#brew install protobuf 
go install google.golang.org/protobuf/cmd/protoc-gen-go@latest
go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@latest
```

2. Generate protobuf code:
```bash
protoc --go_out=. --go_opt=paths=source_relative \
       --go-grpc_out=. --go-grpc_opt=paths=source_relative \
       proto/inference/inference.proto
```

3. Build:
```bash
go build ./cmd/worker
go build ./cmd/frontend
go build ./cmd/client
```

## Architecture

- **cmd/**: Entry points for services
- **internal/**: Private application code
- **proto/**: gRPC service definitions
- **ml/**: Python ML code and models