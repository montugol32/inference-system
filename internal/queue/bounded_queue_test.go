package queue

import (
	"context"
	"sync"
	"testing"
	"time"
)

func newReq(id string) *QueuedRequest {
	return &QueuedRequest{
		Ctx:        context.Background(),
		InputText:  "test",
		RequestID:  id,
		EnqueuedAt: time.Now(),
		RespCh:     make(chan *QueuedResponse, 1),
	}
}

func TestEnqueueUpToCapacity(t *testing.T) {
	q := NewBoundedQueue(3)

	for i := 0; i < 3; i++ {
		if err := q.Enqueue(newReq("req")); err != nil {
			t.Fatalf("Enqueue %d within capacity failed: %v", i, err)
		}
	}

	if got := q.Depth(); got != 3 {
		t.Errorf("Depth() = %d, want 3", got)
	}
}

func TestEnqueueRejectsWhenFull(t *testing.T) {
	q := NewBoundedQueue(2)

	for i := 0; i < 2; i++ {
		if err := q.Enqueue(newReq("req")); err != nil {
			t.Fatalf("Enqueue %d within capacity failed: %v", i, err)
		}
	}

	if err := q.Enqueue(newReq("overflow")); err == nil {
		t.Fatal("Enqueue beyond capacity returned nil, want rejection")
	}

	if got := q.Depth(); got != 2 {
		t.Errorf("Depth() = %d after rejection, want 2 — rejected request must not count", got)
	}
}

// Enqueue must never block the gRPC handler, even when the queue is full.
func TestEnqueueDoesNotBlockWhenFull(t *testing.T) {
	q := NewBoundedQueue(1)

	if err := q.Enqueue(newReq("first")); err != nil {
		t.Fatalf("first Enqueue failed: %v", err)
	}

	done := make(chan struct{})
	go func() {
		_ = q.Enqueue(newReq("second"))
		close(done)
	}()

	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("Enqueue blocked on a full queue, want immediate rejection")
	}
}

func TestDequeueReturnsEnqueuedRequest(t *testing.T) {
	q := NewBoundedQueue(1)
	req := newReq("req-1")

	if err := q.Enqueue(req); err != nil {
		t.Fatalf("Enqueue failed: %v", err)
	}

	got, err := q.Dequeue(context.Background())
	if err != nil {
		t.Fatalf("Dequeue failed: %v", err)
	}
	if got.RequestID != "req-1" {
		t.Errorf("RequestID = %q, want %q", got.RequestID, "req-1")
	}
	if depth := q.Depth(); depth != 0 {
		t.Errorf("Depth() = %d after Dequeue, want 0", depth)
	}
}

// Dequeue blocks on an empty queue; a cancelled context must release it so
// processor goroutines can exit on shutdown instead of leaking.
func TestDequeueRespectsContextCancellation(t *testing.T) {
	q := NewBoundedQueue(1)
	ctx, cancel := context.WithCancel(context.Background())

	errCh := make(chan error, 1)
	go func() {
		_, err := q.Dequeue(ctx)
		errCh <- err
	}()

	cancel()

	select {
	case err := <-errCh:
		if err != context.Canceled {
			t.Errorf("Dequeue err = %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		t.Fatal("Dequeue did not return after context cancellation")
	}
}

func TestCapacityReported(t *testing.T) {
	q := NewBoundedQueue(7)
	if got := q.Capacity(); got != 7 {
		t.Errorf("Capacity() = %d, want 7", got)
	}
}

// Depth must stay accurate under concurrent producers and consumers. Run with
// -race to also catch unsynchronised access to the counter.
func TestConcurrentEnqueueDequeue(t *testing.T) {
	const (
		producers       = 8
		consumers       = 4
		perProducer     = 50
		capacity        = 16
		totalEnqueueTry = producers * perProducer
	)

	q := NewBoundedQueue(capacity)

	var (
		mu       sync.Mutex
		accepted int
		consumed int
	)

	var producerWg sync.WaitGroup
	for p := 0; p < producers; p++ {
		producerWg.Add(1)
		go func() {
			defer producerWg.Done()
			for i := 0; i < perProducer; i++ {
				if err := q.Enqueue(newReq("req")); err == nil {
					mu.Lock()
					accepted++
					mu.Unlock()
				}
			}
		}()
	}

	ctx, cancel := context.WithCancel(context.Background())
	var consumerWg sync.WaitGroup
	for c := 0; c < consumers; c++ {
		consumerWg.Add(1)
		go func() {
			defer consumerWg.Done()
			for {
				if _, err := q.Dequeue(ctx); err != nil {
					return
				}
				mu.Lock()
				consumed++
				mu.Unlock()
			}
		}()
	}

	producerWg.Wait()

	// Let consumers drain whatever is still buffered before stopping them.
	deadline := time.After(5 * time.Second)
	for {
		mu.Lock()
		drained := consumed == accepted
		mu.Unlock()
		if drained {
			break
		}
		select {
		case <-deadline:
			t.Fatal("consumers did not drain the queue in time")
		case <-time.After(time.Millisecond):
		}
	}

	cancel()
	consumerWg.Wait()

	mu.Lock()
	defer mu.Unlock()

	if accepted > totalEnqueueTry {
		t.Errorf("accepted = %d, cannot exceed attempted %d", accepted, totalEnqueueTry)
	}
	if consumed != accepted {
		t.Errorf("consumed = %d, want %d (every accepted request must be delivered exactly once)", consumed, accepted)
	}
	if got := q.Depth(); got != 0 {
		t.Errorf("Depth() = %d after full drain, want 0", got)
	}
}

// Depth is read straight off the channel, so it must stay within [0, capacity]
// at every instant. A separate counter updated after the channel send would
// briefly report -1 when a consumer wins the race between the two operations.
func TestDepthStaysInBoundsUnderChurn(t *testing.T) {
	const capacity = 4
	q := NewBoundedQueue(capacity)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var wg sync.WaitGroup

	// Hammer the queue with tight enqueue/dequeue churn to maximise the chance
	// of observing a torn read.
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 500; j++ {
				_ = q.Enqueue(newReq("req"))
			}
		}()
	}
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 500; j++ {
				dctx, dcancel := context.WithTimeout(ctx, 5*time.Millisecond)
				_, _ = q.Dequeue(dctx)
				dcancel()
			}
		}()
	}

	observer := make(chan struct{})
	go func() {
		defer close(observer)
		for {
			select {
			case <-ctx.Done():
				return
			default:
			}
			if d := q.Depth(); d < 0 || d > capacity {
				t.Errorf("Depth() = %d, outside valid range [0, %d]", d, capacity)
				return
			}
		}
	}()

	wg.Wait()
	cancel()
	<-observer
}

// Depth must never exceed the configured capacity, however hard producers push.
func TestDepthNeverExceedsCapacity(t *testing.T) {
	const capacity = 4
	q := NewBoundedQueue(capacity)

	var wg sync.WaitGroup
	for p := 0; p < 8; p++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 100; i++ {
				_ = q.Enqueue(newReq("req"))
				if d := q.Depth(); d > capacity {
					t.Errorf("Depth() = %d, exceeds capacity %d", d, capacity)
					return
				}
			}
		}()
	}
	wg.Wait()
}
