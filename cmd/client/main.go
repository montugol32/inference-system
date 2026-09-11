package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"sort"
	"sync"
	"time"

	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
)

var (
	addr        = flag.String("addr", "localhost:50051", "Worker address")
	text        = flag.String("text", "Hello ML Inference!", "Input text")
	numRequests = flag.Int("n", 1, "Total requests to send")
	concurrency = flag.Int("c", 1, "Requests in flight at once")
	timeout     = flag.Duration("timeout", 70*time.Second, "Per-request timeout")
	verbose     = flag.Bool("v", false, "Print each response body (load runs print a summary instead)")
)

func generateRequestID(i int) string {
	return fmt.Sprintf("%s-%03d", time.Now().Format("20060102-150405.000"), i)
}

type result struct {
	requestID string
	workerID  string
	output    string
	code      string
	latency   time.Duration
	breakdown *pb.LatencyBreakdown
	err       error
}

func sendOne(ctx context.Context, client pb.InferenceServiceClient, i int) result {
	req := &pb.PredictRequest{
		RequestId:    generateRequestID(i),
		InputText:    *text,
		TimeoutMs:    timeout.Milliseconds(),
		ModelVersion: "v1",
	}

	reqCtx, cancel := context.WithTimeout(ctx, *timeout)
	defer cancel()

	start := time.Now()
	resp, err := client.Predict(reqCtx, req)
	latency := time.Since(start)

	if err != nil {
		return result{
			requestID: req.RequestId,
			code:      status.Code(err).String(),
			latency:   latency,
			err:       err,
		}
	}
	return result{
		requestID: resp.RequestId,
		workerID:  resp.WorkerId,
		output:    resp.OutputText,
		code:      "OK",
		latency:   latency,
		breakdown: resp.LatencyBreakdown,
	}
}

// runLoad fires numRequests through a fixed-size worker pool, so at most
// `concurrency` are in flight at any moment.
func runLoad(client pb.InferenceServiceClient) []result {
	jobs := make(chan int)
	results := make([]result, *numRequests)

	var wg sync.WaitGroup
	for w := 0; w < *concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range jobs {
				results[i] = sendOne(context.Background(), client, i)
			}
		}()
	}

	start := time.Now()
	for i := 0; i < *numRequests; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()

	log.Printf("Sent %d requests at concurrency %d in %v", *numRequests, *concurrency, time.Since(start).Round(time.Millisecond))
	return results
}

func percentile(sorted []time.Duration, p float64) time.Duration {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(float64(len(sorted)-1) * p)
	return sorted[idx]
}

func summarize(results []result) int {
	byCode := map[string]int{}
	var okLatencies []time.Duration
	byWorker := map[string]int{}

	for _, r := range results {
		byCode[r.code]++
		if r.err == nil {
			okLatencies = append(okLatencies, r.latency)
			byWorker[r.workerID]++
		}
	}

	log.Printf("\n=== Status codes ===")
	codes := make([]string, 0, len(byCode))
	for c := range byCode {
		codes = append(codes, c)
	}
	sort.Strings(codes)
	for _, c := range codes {
		log.Printf("  %-20s %d", c, byCode[c])
	}

	if len(byWorker) > 0 {
		log.Printf("\n=== Successful requests per worker ===")
		ids := make([]string, 0, len(byWorker))
		for id := range byWorker {
			ids = append(ids, id)
		}
		sort.Strings(ids)
		for _, id := range ids {
			log.Printf("  %-20s %d", id, byWorker[id])
		}
	}

	if len(okLatencies) > 0 {
		sort.Slice(okLatencies, func(i, j int) bool { return okLatencies[i] < okLatencies[j] })
		log.Printf("\n=== Latency (successful only) ===")
		log.Printf("  min   %v", okLatencies[0].Round(time.Millisecond))
		log.Printf("  p50   %v", percentile(okLatencies, 0.50).Round(time.Millisecond))
		log.Printf("  p95   %v", percentile(okLatencies, 0.95).Round(time.Millisecond))
		log.Printf("  max   %v", okLatencies[len(okLatencies)-1].Round(time.Millisecond))
	}

	// Non-zero exit only if nothing succeeded; partial shedding is a valid
	// outcome for a backpressure test, not a failure of the run itself.
	if len(okLatencies) == 0 {
		return 1
	}
	return 0
}

func printSingle(r result) {
	if r.err != nil {
		log.Fatalf("Predict failed :%v ", r.err)
	}

	log.Printf("\n=== Response ===")
	log.Printf("Request ID : %s", r.requestID)
	log.Printf("worker Id: %s", r.workerID)
	log.Printf("Output :%s", r.output)
	log.Printf("Total latency : client-measured %v", r.latency.Round(time.Millisecond))

	if r.breakdown != nil {
		log.Printf("\n=== Latency Breakdown ===")
		log.Printf("Queue wait:    %dms", r.breakdown.QueueWaitMs)
		log.Printf("Preprocess:    %dms", r.breakdown.PreproccessMs)
		log.Printf("Batch wait:    %dms", r.breakdown.BatchWaitMs)
		log.Printf("Compute:       %dms", r.breakdown.ComputeMs)
		log.Printf("Postprocess:   %dms", r.breakdown.PostprocessMs)

		total := r.breakdown.QueueWaitMs + r.breakdown.PreproccessMs +
			r.breakdown.BatchWaitMs + r.breakdown.ComputeMs + r.breakdown.PostprocessMs
		log.Printf("sum :   %d ms", total)
	}
}

func main() {
	flag.Parse()

	conn, err := grpc.NewClient(*addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		log.Fatalf("Failed to connect :%v ", err)
	}
	defer conn.Close()

	client := pb.NewInferenceServiceClient(conn)

	if *numRequests == 1 && *concurrency == 1 {
		log.Printf("Sending request to %s", *addr)
		log.Printf("Input text :%s", *text)
		printSingle(sendOne(context.Background(), client, 0))
		return
	}

	log.Printf("Load test → %s  (n=%d, c=%d)", *addr, *numRequests, *concurrency)
	results := runLoad(client)

	if *verbose {
		for _, r := range results {
			if r.err != nil {
				log.Printf("  %s  %-18s %v", r.requestID, r.code, r.err)
			} else {
				log.Printf("  %s  %-18s %s  %v", r.requestID, r.code, r.workerID, r.latency.Round(time.Millisecond))
			}
		}
	}

	os.Exit(summarize(results))
}
