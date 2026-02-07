FROM golang:1.25-alpine AS builder

RUN apk add --no-cache git protobuf-dev

WORKDIR /app

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN go build -o /client ./cmd/client

FROM alpine:latest

RUN apk --no-cache add ca-certificates

WORKDIR /root/

COPY --from=builder /client .

ENTRYPOINT ["./client"]