package main

import (
	"context"
	"flag"
	"log"
	"time"

	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

var (
	addr = flag.String("addr", "localhost:50051", "Worker address")
	text = flag.String("text", "Hello ML Inference!", "Input text")
)

func generateRequestID() string {
	return time.Now().Format("20060102-150405.000")
}

func main() {
	flag.Parse()

	conn, err := grpc.Dial(*addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		log.Fatalf("Failed to connect :%v ", err)
	}
	defer conn.Close()

	client := pb.NewInferenceServiceClient(conn)

	req := &pb.PredictRequest{
		RequestId:    generateRequestID(),
		InputText:    *text,
		TimeoutMs:    5000,
		ModelVersion: "v1",
	}

	log.Printf("Sending request :%s", req.RequestId)
	log.Printf("Input text :%s", req.InputText)

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	start := time.Now()
	resp, err := client.Predict(ctx, req)
	if err != nil {
		log.Fatalf("Predict failed :%v ", err)
	}
	totalTime := time.Since(start).Milliseconds()

	log.Printf("\n=== Response ===")
	log.Printf("Request ID : %s", resp.RequestId)
	log.Printf("worker Id: %s", resp.WorkerId)
	log.Printf("Output :%s", resp.OutputText)
	log.Printf("Total latency : %d ms (client-measured : %d ms) ", resp.LatencyMs, totalTime)

	if resp.LatencyBreakdown != nil {
		log.Printf("\n=== Latency Breakdown ===")
		log.Printf("Queue wait:    %dms", resp.LatencyBreakdown.QueueWaitMs)
		log.Printf("Preprocess:    %dms", resp.LatencyBreakdown.PreproccessMs)
		log.Printf("Batch wait:    %dms", resp.LatencyBreakdown.BatchWaitMs)
		log.Printf("Compute:       %dms", resp.LatencyBreakdown.ComputeMs)
		log.Printf("Postprocess:   %dms", resp.LatencyBreakdown.PostprocessMs)
	}

	total := resp.LatencyBreakdown.QueueWaitMs + resp.LatencyBreakdown.PreproccessMs + resp.LatencyBreakdown.BatchWaitMs + resp.LatencyBreakdown.ComputeMs + resp.LatencyBreakdown.PostprocessMs
	log.Printf("sum :   %d ms", total)

}
