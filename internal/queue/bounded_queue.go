package queue

import (
	"context"
	"fmt"
	"time"
)

type QueuedRequest struct {
	Ctx        context.Context
	InputText  string
	RequestID  string
	MaxTokens  int32
	EnqueuedAt time.Time
	RespCh     chan *QueuedResponse
}

type QueuedResponse struct {
	OutputText      string
	TokensGenerated int32
	QueueWaitMs     int64
	InferTimeMs     int64
	Err             error
}

type BoundedQueue struct {
	ch       chan *QueuedRequest
	capacity int
}

func NewBoundedQueue(capacity int) *BoundedQueue {
	return &BoundedQueue{
		ch:       make(chan *QueuedRequest, capacity),
		capacity: capacity,
	}
}

func (q *BoundedQueue) Enqueue(req *QueuedRequest) error {
	select {
	case q.ch <- req:
		return nil
	default:
		return fmt.Errorf("queue full (capacity %d): request %s rejected", q.capacity, req.RequestID)
	}
}

func (q *BoundedQueue) Dequeue(ctx context.Context) (*QueuedRequest, error) {
	select {
	case req := <-q.ch:
		return req, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// Depth reads the channel's own buffered count rather than a separate counter,
// which would drift (and briefly go negative) between the send and the increment.
func (q *BoundedQueue) Depth() int64 {
	return int64(len(q.ch))
}

func (q *BoundedQueue) Capacity() int {
	return q.capacity
}
