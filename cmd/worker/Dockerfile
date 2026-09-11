FROM golang:1.25-alpine AS builder

RUN apk add --no-cache git protobuf-dev

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN go build -o /worker ./cmd/worker

FROM alpine:latest

RUN apk --no-cache add ca-certificates

WORKDIR /root/

COPY --from=builder /worker .

EXPOSE 50051 9100

ENTRYPOINT ["./worker"]

CMD ["--port","50051","--id","worker-docker"]

