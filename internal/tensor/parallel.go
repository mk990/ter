package tensor

import (
	"runtime"
	"sync"
)

// Split independent rows into contiguous ranges. Report malformed weight
// errors on the caller's goroutine after all workers have stopped.
func ParallelRows(n int, fn func(int)) {
	workers := runtime.GOMAXPROCS(0)
	if workers > 4 {
		workers = 4
	}
	if workers < 2 || n < 12 {
		for i := 0; i < n; i++ {
			fn(i)
		}
		return
	}
	var wg sync.WaitGroup
	var failures [4]any
	wg.Add(workers)
	for j := 0; j < workers; j++ {
		go func(j int) {
			defer wg.Done()
			defer func() { failures[j] = recover() }()
			for i := j * n / workers; i < (j+1)*n/workers; i++ {
				fn(i)
			}
		}(j)
	}
	wg.Wait()
	for _, e := range failures {
		if e != nil {
			panic(e)
		}
	}
}
