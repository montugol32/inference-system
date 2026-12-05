FROM golang:1.25-alpine AS builder

RUN apk add --no-cache git protobuf-dev

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN go build -o /gateway ./cmd/gateway

FROM alpine:latest

RUN apk --no-cache add ca-certificates

WORKDIR /root

COPY --from=builder /gateway .

EXPOSE 8443 9100

ENTRYPOINT [ "./gateway" ]

# --target is the frontend's gRPC address; the k8s manifest sets it too.
CMD ["--port","8443","--metrics-port","9100","--target","dns:///frontend:8080"]
