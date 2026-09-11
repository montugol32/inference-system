FROM golang:1.25-alpine AS builder

RUN apk add --no-cache git protobuf-dev

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN go build -o /frontend ./cmd/frontend

FROM alpine:latest

RUN apk --no-cache add ca-certificates

WORKDIR /root

COPY --from=builder /frontend .

EXPOSE 8080 9100

ENTRYPOINT [ "./frontend" ]

# --workers takes one comma-separated value; docker-compose overrides this.
CMD ["--port","8080","--workers","worker-1:50051,worker-2:50051,worker-3:50051"]