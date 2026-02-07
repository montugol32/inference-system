package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"sync"
	"time"

	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

var (
	port    = flag.Int("port", 8080, "Frontend server prot")
	workers = flag.String("worker", "localhost:50051,localhost:50052,localhost:50053", "comma-separated worker addresses")
)

type Frontend struct {
	pb.UnimplementedInferenceServiceServer
	workerPool *WorkerPool
}

type WorkerPool struct {
	clients []pb.InferenceServiceClient
	mu      sync.RWMutex
	current int
}

func NewWorkerPool(addresses []string) (*WorkerPool, error) {
	pool := &WorkerPool{
		clients: make([]pb.InferenceServiceClient, 0, len(addresses)),
	}

	for _, addr := range addresses {
		conn, err := grpc.Dial(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
		if err != nil {
			log.Printf(" Failed to connect worker %s: %v", addr, err)
			continue
		}
		client := pb.NewInferenceServiceClient(conn)
		pool.clients = append(pool.clients, client)
		log.Printf("Connected to worker: %s ", addr)
	}

	if len(pool.clients) == 0 {
		return nil, fmt.Errorf("no worker available")
	}
	return pool, nil
}

func parseWorkers(workerStr string) []string {
	if workerStr == "" {
		return nil
	}
	var result []string

	for i := 0; i < len(workerStr); {
		end := i

		for end < len(workerStr) && workerStr[end] != ',' {
			end++
		}
		addr := workerStr[i:end]

		start := 0
		for start < len(addr) && addr[start] == ' ' {
			start++
		}
		addrEnd := len(addr)
		for addrEnd > start && addr[addrEnd-1] == ' ' {
			addrEnd--
		}

		if addrEnd > start {
			result = append(result, addr[start:addrEnd])
		}
		i = end + 1
	}
	return result
}

func (p *WorkerPool) GetNext() pb.InferenceServiceClient {
	p.mu.Lock()
	defer p.mu.Unlock()

	client := p.clients[p.current]
	p.current = (p.current + 1) % len(p.clients)
	return client
}

func (f *Frontend) Predict(ctx context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
	startTime := time.Now()

	log.Printf("[Frontend] Received request:%s", req.RequestId)

	//get available worker
	worker := f.workerPool.GetNext()

	//ctx timeout
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()

	resp, err := worker.Predict(ctx, req)
	if err != nil {
		log.Printf("[Frontend] Error forwarding to worker:%v", err)
		return nil, err
	}

	elapsed := time.Since(startTime).Milliseconds()
	log.Printf("[Frontend] Completed request :%s (total:%dms,worker:%s)", req.RequestId, elapsed, resp.WorkerId)
	return resp, nil
}

func main() {
	flag.Parse()

	// worker address
	workerAddr := parseWorkers(*workers)

	if len(workerAddr) == 0 {
		log.Fatal("No worker address provided")
	}
	// worker pool
	pool, err := NewWorkerPool(workerAddr)

	if err != nil {
		log.Fatalf("Failed to create worker pool:%v", err)
	}

	// create frontend service
	frontend := &Frontend{
		workerPool: pool,
	}

	// grpc server
	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", *port))
	if err != nil {
		log.Fatalf("failed to listen:%v", err)
	}
	grpsServer := grpc.NewServer()
	pb.RegisterInferenceServiceServer(grpsServer, frontend)

	log.Printf("Frontend listing on port %d", *port)
	log.Printf("Connected to %d workers", len(pool.clients))

	if err := grpsServer.Serve(lis); err != nil {
		log.Fatalf("Failed to serve:%v", err)
	}
}
