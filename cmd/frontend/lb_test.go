package main

import (
	"context"
	"net"
	"sync"
	"testing"
	"time"

	pb "github.com/montugol32/inference-system/proto/inference"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/resolver"
	"google.golang.org/grpc/resolver/manual"
)

// fakeWorker serves one request at a time, like a real worker with --processors 1,
// so a slow worker builds a backlog and its in-flight count stays high.
type fakeWorker struct {
	pb.UnimplementedInferenceServiceServer
	id    string
	delay time.Duration
	mu    sync.Mutex
}

func (w *fakeWorker) Predict(ctx context.Context, req *pb.PredictRequest) (*pb.PredictResponce, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	time.Sleep(w.delay)
	return &pb.PredictResponce{RequestId: req.RequestId, WorkerId: w.id}, nil
}

func startFakeWorker(t *testing.T, id string, delay time.Duration) string {
	t.Helper()
	lis, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	s := grpc.NewServer()
	pb.RegisterInferenceServiceServer(s, &fakeWorker{id: id, delay: delay})
	go s.Serve(lis)
	t.Cleanup(s.Stop)
	return lis.Addr().String()
}

// split sends n calls, c at a time, through a client using the given policy and
// returns how many each worker served.
func split(t *testing.T, policy string, n, c int) map[string]int {
	t.Helper()
	fast := startFakeWorker(t, "fast", 5*time.Millisecond)
	slow := startFakeWorker(t, "slow", 20*time.Millisecond)

	cfg, err := lbServiceConfig(policy, 10)
	if err != nil {
		t.Fatal(err)
	}
	r := manual.NewBuilderWithScheme("test")
	r.InitialState(resolver.State{Addresses: []resolver.Address{{Addr: fast}, {Addr: slow}}})
	conn, err := grpc.NewClient("test:///workers",
		grpc.WithResolvers(r),
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithDefaultServiceConfig(cfg),
	)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	client := pb.NewInferenceServiceClient(conn)

	// Connect to both workers before measuring: the first picks would otherwise
	// all go to whichever worker became ready first.
	for i := 0; i < 4; i++ {
		if _, err := client.Predict(context.Background(), &pb.PredictRequest{RequestId: "warm"}); err != nil {
			t.Fatal(err)
		}
	}
	time.Sleep(50 * time.Millisecond)

	counts := map[string]int{}
	var mu sync.Mutex
	jobs := make(chan int)
	var wg sync.WaitGroup
	for g := 0; g < c; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range jobs {
				resp, err := client.Predict(context.Background(), &pb.PredictRequest{RequestId: "x"})
				if err != nil {
					t.Error(err)
					return
				}
				mu.Lock()
				counts[resp.WorkerId]++
				mu.Unlock()
			}
		}()
	}
	for i := 0; i < n; i++ {
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	return counts
}

func TestRoundRobinIgnoresLoad(t *testing.T) {
	got := split(t, "round_robin", 60, 6)
	// Turn-taking: an even split even though one worker is 4x slower.
	if d := got["fast"] - got["slow"]; d < -2 || d > 2 {
		t.Fatalf("round_robin split %v, want about 30/30", got)
	}
	t.Logf("round_robin: %v", got)
}

func TestLeastRequestFavoursFastWorker(t *testing.T) {
	got := split(t, "least_request", 60, 6)
	// The slow worker's calls stay in flight longer, so it is picked less.
	if share := float64(got["fast"]) / 60; share < 0.65 {
		t.Fatalf("least_request split %v (fast share %.2f), want fast > 65%%", got, share)
	}
	t.Logf("least_request: %v", got)
}

func TestLBServiceConfigRejectsBadFlags(t *testing.T) {
	for _, tc := range []struct {
		policy string
		count  int
	}{{"random", 10}, {"least_request", 1}, {"least_request", 11}} {
		if _, err := lbServiceConfig(tc.policy, tc.count); err == nil {
			t.Errorf("lbServiceConfig(%q, %d): want error", tc.policy, tc.count)
		}
	}
}
