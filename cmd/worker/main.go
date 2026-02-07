package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"net"
	"time"

	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
)

type server struct {
	pb.UnimplementedInferenceServiceServer
	workerID string
}

var (
	port     = flag.Int("port", 50051, "The server port")
	workerID = flag.String("id", "worker-1", "worker id")
)

func (s *server) Predict(ctx context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
	startTime := time.Now()

	log.Printf("[%s] Received request : %s (text: %s)", s.workerID, req.RequestId, req.InputText)

	queueStart := time.Now()
	time.Sleep(5 * time.Millisecond)
	queueWait := time.Since(queueStart).Milliseconds()

	preProcessStart := time.Now()
	time.Sleep(2 * time.Millisecond)
	preProcessTime := time.Since(preProcessStart).Milliseconds()

	batchStart := time.Now()
	time.Sleep(3 * time.Millisecond)
	batchWait := time.Since(batchStart).Milliseconds()

	computeStart := time.Now()
	time.Sleep(3 * time.Millisecond)
	output := reverseString(req.InputText)
	computeTime := time.Since(computeStart).Milliseconds()

	postProcessStart := time.Now()
	time.Sleep(2 * time.Millisecond)
	postProcessTime := time.Since(postProcessStart).Milliseconds()

	totalLatency := time.Since(startTime).Milliseconds()

	responce := &pb.PredictResponce{
		RequestId:  req.RequestId,
		OutputText: output,
		LatencyMs:  totalLatency,
		WorkerId:   s.workerID,
		LatencyBreakdown: &pb.LatencyBreakdown{
			QueueWaitMs:   queueWait,
			PreproccessMs: preProcessTime,
			BatchWaitMs:   batchWait,
			ComputeMs:     computeTime,
			PostprocessMs: postProcessTime,
		},
	}

	log.Printf("[%s] Completed request :% s (latency : %d ms)", s.workerID, req.RequestId, totalLatency)

	return responce, nil
}

func reverseString(s string) string {
	runes := []rune(s)
	for i, j := 0, len(runes)-1; i < j; i, j = i+1, j-1 {
		runes[i], runes[j] = runes[j], runes[i]
	}
	return string(runes)
}

func main() {
	flag.Parse()
	//TCP listen
	lis, err := net.Listen("tcp", fmt.Sprintf(":%d", *port))
	if err != nil {
		log.Fatalf("Failed to listen : %v", err)
	}

	grpcServer := grpc.NewServer()

	pb.RegisterInferenceServiceServer(grpcServer, &server{
		workerID: *workerID,
	})

	log.Printf("worker [%s] listening on port %d", *workerID, *port)

	if err := grpcServer.Serve(lis); err != nil {
		log.Fatalf("Failed to serve:% v", err)
	}

}
